"""Residual text evidence and an optional training-only pair ranking objective."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import core as c
import train as base


def gap_bounds(doc):
    """Half-open span strictly between the two mentions in THIS tokenizer."""
    if not len(doc.pairs):
        return np.zeros((0, 2), dtype=np.int64)
    left, right = np.asarray(doc.token_ix, dtype=np.int64)[doc.pairs].transpose(1, 0, 2)
    lo = np.minimum(left[:, 1], right[:, 1]) + 1
    hi = np.maximum(left[:, 0], right[:, 0])
    valid = (doc.nesting == 0) & (hi > lo)
    return np.stack((np.where(valid, lo, 0), np.where(valid, hi, 0)), 1)


def pool(tokens, bounds, placebo):
    x = tokens.float()
    lo, hi = bounds.unbind(1)
    if placebo:
        return x.mean(0, keepdim=True).expand(len(lo), -1)
    # Prefix sums avoid a pairs × tokens × hidden tensor.
    acc = F.pad(x.cumsum(0), (0, 0, 1, 0))
    return (acc[hi] - acc[lo]) / (hi - lo).clamp_min(1).unsqueeze(-1)


class BridgeRE(c.GraphRE):
    """Unchanged encoder and graph. A zero-initialized residual for nonempty gaps."""
    def __init__(self, encoder, width, context):
        super().__init__(encoder, width, 'joint', depth=3)
        self.placebo = context == 'doc'
        self.text = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.GELU())
        self.gate = nn.Linear(2 * 256, 96)
        self.extra = nn.Linear(96, len(c.RELATIONS))
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)

    def forward(self, doc, indices, cached, device, pad_id, pair_chunk=512):
        if cached is not None:
            raise ValueError("This student needs token embeddings")
        tokens = self.encode_tokens(self.encoder, doc, device, pad_id)
        pooled = self.pool_mentions(tokens, doc)
        kinds = c.tensor(doc.kinds, device)
        kv = self.kind_embedding(kinds)
        states = self.node_projection(torch.cat((pooled, kv), dim=-1))
        adj = c.tensor(doc.adjacency, device)
        for layer in self.graph:
            states = layer(states, adj)
        bounds = c.tensor(doc.gaps[indices], device)
        evidence = self.text(pool(tokens, bounds, self.placebo))
        outputs = []
        for offset in range(0, len(indices), pair_chunk):
            sl = slice(offset, offset + pair_chunk)
            ids = indices[sl]
            head, tail = c.tensor(doc.pairs[ids], device).unbind(-1)
            h, t = states[head], states[tail]
            pair = torch.cat((h, t, (h - t).abs(), h * t), -1)
            feat = torch.cat((
                pair, kv[head], kv[tail],
                self.types_embedding(kinds[head] * len(c.ENTITY_TYPES) + kinds[tail]),
                self.nesting_embedding(c.tensor(doc.nesting[ids], device)),
                self.distance_embedding(c.tensor(doc.distance_bin[ids], device)),
                self.features(c.tensor(doc.features[ids], device)),
            ), -1)
            logits = self.classifier(feat)
            gate = torch.sigmoid(self.gate(torch.cat((h, t), -1)))
            valid = (bounds[sl, 1] > bounds[sl, 0])[:, None]
            outputs.append(logits + self.extra(gate * evidence[sl]) * valid)
        return torch.cat(outputs)


def make(cfg, folder, device):
    if cfg["context"] == 'off':
        return base.load_model(cfg, folder, device)
    enc = base.encoder(folder, device)
    return BridgeRE(enc, enc.config.hidden_size, cfg["context"]).to(device)


def rivals(doc, ids, teacher, mode, rng):
    """For each disjoint positive choose a sampled negative sharing one endpoint.
    Swap only with the same entity type. Hardness is the teacher's label-vs-null
    margin, never a prediction from development or held-out documents.
    """
    labels = doc.pair_labels[ids]
    eligible = doc.nesting[ids] == 0
    pos = np.flatnonzero(eligible & (labels > 0))
    neg = np.flatnonzero(eligible & (labels == 0))
    if not len(pos) or not len(neg):
        return np.empty((0, 3), np.int64)
    u, v = doc.pairs[ids].T
    related = ((u[pos, None] == u[neg]) & (doc.kinds[v[pos, None]] == doc.kinds[v[neg]]))
    related |= ((v[pos, None] == v[neg]) & (doc.kinds[u[pos, None]] == doc.kinds[u[neg]]))
    related &= doc.legal[ids[neg][None, :], labels[pos, None]]
    i, j = np.nonzero(related)
    if not len(i):
        return np.empty((0, 3), np.int64)
    if mode == "hard":
        k = ids[neg[j]]
        scores = teacher[k, labels[pos[i]]] - teacher[k, 0]
    else:
        scores = rng.random(len(i))
    order = np.lexsort((-scores, i))
    select = order[np.r_[True, np.diff(i[order]) != 0]]
    p = pos[i[select]]
    return np.stack([p, neg[j[select]], labels[p]], axis=1)


def rank_loss(logits, triples):
    if not len(triples):
        return logits.new_zeros(())
    a, b, rel = torch.as_tensor(triples, device=logits.device).unbind(1)
    good = logits[a, rel] - logits[a, 0]
    bad = logits[b, rel] - logits[b, 0]
    return F.softplus(1.0 + bad - good).mean()
