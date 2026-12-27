"""Context alternatives on the same trunk as BridgeRE."""

import numpy as np
import torch
from torch import nn

import core as c
import train as base
from bridge.model import BridgeRE, pool
from bridge.model import make as original


def attend(tokens, keys, queries, bounds):
    # A row with an empty gap has an exactly zero output, including in mixed precision.
    lo, hi = bounds.unbind(1)
    pos = torch.arange(len(tokens), device=tokens.device)
    mask = (pos[None, :] >= lo[:, None]) & (pos[None, :] < hi[:, None])
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        scores = queries.float() @ keys.float().T / (queries.shape[1] ** 0.5)
        prob = scores.masked_fill(~mask, -1.0e9).softmax(dim=1) * mask
        return prob @ tokens.float()


def outside(doc, indices, length):
    a, b = np.asarray(doc.token_ix, dtype=np.int64)[doc.pairs[indices]].transpose(1, 0, 2)
    start = np.minimum(a[:, 0], b[:, 0])
    end = np.maximum(a[:, 1], b[:, 1]) + 1
    return np.stack((np.maximum(0, start - 8), start, end, np.minimum(length, end + 8)), 1)


class ExtraContext(BridgeRE):
    def __init__(self, enc, width, context):
        super().__init__(enc, width, "gap")
        self.context = context
        if context in ("attention", "adaptive", "heads"):
            self.key = nn.Linear(width, 64, bias=False)
            self.query = nn.Linear(512, 64, bias=False)
            if context == "adaptive":
                self.select = nn.Linear(512, 1)
            if context == "heads" and width % 4:
                raise ValueError("Width must be divisible by 4")
        elif context == "multi":
            self.outer = nn.Linear(width * 2, 96, bias=False)
        else:
            raise ValueError(context)

    def forward(self, doc, indices, cached, device, pad_id, pair_chunk=512):
        if cached is not None:
            raise ValueError("Token states required")
        tokens = self.encode_tokens(self.encoder, doc, device, pad_id)
        pooled = self.pool_mentions(tokens, doc)
        kinds = c.tensor(doc.kinds, device)
        kv = self.kind_embedding(kinds)
        states = self.node_projection(torch.cat((pooled, kv), dim=-1))
        adj = c.tensor(doc.adjacency, device)
        for layer in self.graph:
            states = layer(states, adj)
        bounds = c.tensor(doc.gaps[indices], device)
        if self.context in ("attention", "adaptive", "heads"):
            keys = self.key(tokens)
        else:
            ext = c.tensor(outside(doc, indices, len(tokens)), device)
            left, right = pool(tokens, ext[:, :2], False), pool(tokens, ext[:, 2:], False)
            evidence = self.text(pool(tokens, bounds, False)) + self.outer(
                torch.cat((left, right), 1)
            )
        outputs = []
        for offset in range(0, len(indices), pair_chunk):
            sl = slice(offset, offset + pair_chunk)
            ids = indices[sl]
            head, tail = c.tensor(doc.pairs[ids], device).unbind(-1)
            h, t = states[head], states[tail]
            pair = torch.cat((h, t, (h - t).abs(), h * t), -1)
            feat = torch.cat(
                (
                    pair,
                    kv[head],
                    kv[tail],
                    self.types_embedding(kinds[head] * len(c.ENTITY_TYPES) + kinds[tail]),
                    self.nesting_embedding(c.tensor(doc.nesting[ids], device)),
                    self.distance_embedding(c.tensor(doc.distance_bin[ids], device)),
                    self.features(c.tensor(doc.features[ids], device)),
                ),
                -1,
            )
            logits = self.classifier(feat)
            endpoints = torch.cat((h, t), -1)
            gate = torch.sigmoid(self.gate(endpoints))
            if self.context in ("attention", "adaptive", "heads"):
                q = self.query(endpoints)
                if self.context == "heads":
                    # Split values as well as keys and queries. No additional value projection.
                    value = torch.cat(
                        [
                            attend(vh, kh, qh, bounds[sl])
                            for vh, kh, qh in zip(
                                tokens.chunk(4, 1), keys.chunk(4, 1), q.chunk(4, 1)
                            )
                        ],
                        1,
                    )
                else:
                    value = attend(tokens, keys, q, bounds[sl])
                    if self.context == "adaptive":
                        a = torch.sigmoid(self.select(endpoints)).float()
                        value = a * value + (1 - a) * pool(tokens, bounds[sl], False)
                v = self.text(value)
            else:
                v = evidence[sl]
            valid = (bounds[sl, 1] > bounds[sl, 0])[:, None]
            outputs.append(logits + self.extra(gate * v) * valid)
        return torch.cat(outputs)


def make(cfg, folder, device):
    if cfg["context"] in ("off", "doc", "gap"):
        return original(cfg, folder, device)
    enc = base.encoder(folder, device)
    return ExtraContext(enc, enc.config.hidden_size, cfg["context"]).to(device)
