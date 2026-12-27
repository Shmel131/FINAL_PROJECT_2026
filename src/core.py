"""BioNNE-R. Adapted from Shmel131/NLP_prolect_2026, notebook blob
0954cd9ffe93add6be7f1d04d4afd06ad7ac0975. See README for the changes.
"""
from functools import lru_cache
from dataclasses import replace
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath
import csv
import json
import math
import random
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm


DATA_REVISION = "e48e79467e706aca696304523ce3f636d4aa8e40"
TEST_REVISION = "6f3296544cd7b4665bd61c5098d1431a271e6bc2"
RUBERT = "DeepPavlov/rubert-base-cased"
MODEL_REVISION = "4036cab694767a299f2b9e6492909664d9414229"
ENTITY_TYPES = ("ANATOMY", "CHEM", "DEVICE", "DISO", "FINDING", "INJURY_POISONING", "LABPROC", "PHYS")
RELATIONS = (
    "no_relation", "ABBREVIATION", "AFFECTS", "ALTERNATIVE_NAME", "APPLIED_TO",
    "ASSOCIATED_WITH", "FINDING_OF", "HAS_CAUSE", "ORIGINS_FROM", "PART_OF",
    "PHYSIOLOGY_OF", "SUBCLASS_OF", "TO_DETECT_OR_STUDY", "TREATED_USING", "USED_IN",
)
TYPE_ID = {name: i for i, name in enumerate(ENTITY_TYPES)}
REL_ID = {name: i for i, name in enumerate(RELATIONS)}
COLUMNS = ("document_id", "relation", "head_text", "head_span", "head_type",
           "tail_text", "tail_span", "tail_type")
MAX_TOKENS = 384
WINDOW_STRIDE = 256
PAIR_DISTANCE = 80
EDGE_TYPES = 13
FEATURE_DIM = 24
DATA_COUNTS = {"train": (716, 23773), "dev": (50, 2521), "test": (154, 7078)}


def save_json(obj, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def download_dataset(destination, splits):
    splits = tuple(splits)
    conf_path = destination / "annotation.conf"
    if conf_path.is_file() and all((destination / split / ".complete").exists() for split in splits):
        return
    revision = TEST_REVISION if splits == ("test",) else DATA_REVISION
    assert "test" not in splits or splits == ("test",)
    url = f"https://codeload.github.com/nerel-ds/NEREL-BIO/tar.gz/{revision}"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        archive = Path(scratch) / "nerel.tgz"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=300) as response, archive.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

        with tarfile.open(archive) as source:
            for member in source:
                parts = PurePosixPath(member.name).parts[1:]
                if not member.isfile() or ".." in parts:
                    continue
                if parts == ("nerel-bio-v1.0", "annotation.conf") and splits != ("test",):
                    target = conf_path
                elif len(parts) >= 5 and parts[:3] == ("BioNNE-R", "data", "ru") and parts[3] in splits:
                    target = destination.joinpath(*parts[3:])
                else:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as original, target.open("wb") as stream:
                    shutil.copyfileobj(original, stream)
    for split in splits:
        expected = (destination / split / f"rus-{split}-rel.tsv")
        if not expected.is_file():
            raise FileNotFoundError(expected)
        (destination / split / ".complete").touch()


@dataclass(frozen=True, order=True)
class Mention:
    start: int
    end: int
    kind: str


def parse_mention(span, kind):
    start, end = map(int, span.split("-"))
    return Mention(start, end, kind)


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_split(root, split, expect_counts=True):
    folder = root / split
    entities = defaultdict(dict)
    for row in read_tsv(folder / f"rus-{split}-ent.tsv"):
        node = parse_mention(row["entity_span"], row["entity_type"])
        entities[row["document_id"]].setdefault(node, row["entity_text"])
    relation_rows = read_tsv(folder / f"rus-{split}-rel.tsv")
    if expect_counts:
        assert (len(entities), len(relation_rows)) == DATA_COUNTS[split]
    gold = defaultdict(set)
    for row in relation_rows:
        doc = row["document_id"]
        head = parse_mention(row["head_span"], row["head_type"])
        tail = parse_mention(row["tail_span"], row["tail_type"])
        gold[doc].add((head, tail, REL_ID[row["relation"]]))
    return folder / "texts", entities, gold


def make_schema(path, train_gold):
    allowed = np.zeros((8, 8, len(RELATIONS)), dtype=bool)
    aliases = {"PRODUCT": "DEVICE"}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(\w+)\s+Arg1:([^,]+),\s*Arg2:([^,\s]+)", line)
        if not match or match[1] not in REL_ID:
            continue
        rel = REL_ID[match[1]]
        for head in match[2].split("|"):
            for tail in match[3].split("|"):
                head_type = aliases.get(head, head)
                tail_type = aliases.get(tail, tail)
                if head_type in TYPE_ID and tail_type in TYPE_ID:
                    allowed[TYPE_ID[head_type], TYPE_ID[tail_type], rel] = True
    if not allowed.any():
        raise ValueError("Не удалось прочитать схему NEREL-BIO")
    for edges in train_gold.values():
        for head, tail, rel in edges:
            allowed[TYPE_ID[head.kind], TYPE_ID[tail.kind], rel] = True
    return allowed


@dataclass
class Document:
    doc_id: str
    mentions: tuple
    surfaces: tuple
    windows: tuple
    token_ix: tuple
    kinds: np.ndarray
    adjacency: np.ndarray
    pairs: np.ndarray
    pair_labels: np.ndarray
    legal: np.ndarray
    features: np.ndarray
    nesting: np.ndarray
    distance_bin: np.ndarray
    context: np.ndarray
    gold: set


def nesting_kind(head, tail):
    if (head.start, head.end) == (tail.start, tail.end):
        return 4
    if head.start <= tail.start and tail.end <= head.end:
        return 1
    if tail.start <= head.start and head.end <= tail.end:
        return 2
    return 3 if max(head.start, tail.start) < min(head.end, tail.end) else 0


def make_windows(ids, tokenizer):
    content_size = MAX_TOKENS - tokenizer.num_special_tokens_to_add()
    last_start = max(len(ids) - content_size, 0)
    starts = list(range(0, last_start, WINDOW_STRIDE)) + [last_start]
    inputs = tuple(np.asarray(tokenizer.build_inputs_with_special_tokens(
        ids[start:start + content_size]), dtype=np.int64) for start in starts)
    return tuple(starts), inputs


@lru_cache(maxsize=100000)
def similarity(a, b):
    # SequenceMatcher can be asymmetric. Keep the ordering of the pair.
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def build_document(doc_id, text, entity_map, gold, tokenizer, schema, reference=None):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)
    offsets = encoded["offset_mapping"]
    if not offsets:
        raise ValueError(f"{doc_id}: отсутствуют токены")
    token_starts, token_ends = tuple(zip(*offsets))
    nodes = tuple(sorted(entity_map, key=lambda m: (m.start, -m.end, m.kind)))
    surfaces = tuple(entity_map[m] for m in nodes)
    lowered = tuple(re.sub(r"\s+", " ", surface.casefold()).strip() for surface in surfaces)
    sentence_ends = [m.end() for m in re.finditer(r"(?:[.!?…](?=\s+[А-ЯA-ZЁ]))|\n+", text)]
    spans = [Mention(min(m.start, m.end), max(m.start, m.end), m.kind) for m in nodes]
    sentence = [bisect_right(sentence_ends, node.start) for node in spans]
    token_ix = []
    for node in spans:
        first = min(bisect_right(token_ends, node.start), len(offsets) - 1)
        last = max(first, bisect_left(token_starts, node.end) - 1)
        token_ix.append((first, last))
    if reference is not None:
        # Distillation is defined over identical ordered mention pairs, even
        # where different tokenizers would change the 80-token cutoff.
        if nodes != reference.mentions or doc_id != reference.doc_id:
            raise ValueError("Mention alignment failed")
        return replace(reference, windows=make_windows(encoded["input_ids"], tokenizer),
                       token_ix=tuple(token_ix))
    kinds = np.asarray([TYPE_ID[m.kind] for m in nodes], dtype=np.int64)
    n = len(nodes)
    adjacency = np.zeros((EDGE_TYPES, n, n), dtype=np.float32)
    adjacency[0] = np.eye(n, dtype=np.float32)
    for step in range(1, 5):
        if step < n:
            adjacency[step] = np.eye(n, k=-step, dtype=np.float32)
            adjacency[step + 4] = np.eye(n, k=step, dtype=np.float32)

    gold_by_pair = defaultdict(set)
    for head, tail, rel in gold:
        gold_by_pair[head, tail].add(rel)

    pairs, labels, legal, features, nesting, distance_bin, context = [], [], [], [], [], [], []
    for i, head in enumerate(spans):
        h_start, h_end = token_ix[i]
        for j, tail in enumerate(spans):
            if i == j:
                continue
            t_start, t_end = token_ix[j]
            nest = nesting_kind(head, tail)
            if nest:
                adjacency[8 + nest, j, i] = 1
            mask = schema[kinds[i], kinds[j]]
            if not mask.any():
                continue
            gap = max(t_start - h_end - 1, h_start - t_end - 1, 0)
            same_sent = sentence[i] == sentence[j]
            if not (nest or same_sent or gap <= PAIR_DISTANCE):
                continue

            class_ids = sorted(gold_by_pair.get((nodes[i], nodes[j]), ()))
            if len(class_ids) > 1:
                class_ids.sort(key=lambda label: (not mask[label], label))
            label = class_ids[0] if class_ids else 0
            char_gap = max(tail.start - head.end, head.start - tail.end, 0)
            h_length, t_length = head.end - head.start, tail.end - tail.start
            intersection = max(0, min(head.end, tail.end) - max(head.start, tail.start))
            token_overlap = max(0, min(h_end, t_end) - max(h_start, t_start) + 1)
            a, b = lowered[i], lowered[j]
            features.append([
                math.log1p(char_gap) / 8, math.log1p(gap) / 5,
                math.log1p(abs(sentence[i] - sentence[j])) / 3,
                math.log1p(max(abs(i - j) - 1, 0)) / 5,
                math.log1p(max(h_length, 0)) / 6, math.log1p(max(t_length, 0)) / 6,
                min(h_length, t_length) / max(h_length, t_length, 1),
                math.log1p(intersection) / 6,
                token_overlap / max(h_end - h_start + 1, t_end - t_start + 1),
                similarity(a, b),
                nest == 1, nest == 2, bool(nest), nest == 3, head.start == tail.start,
                head.end == tail.end, same_sent, a == b, b in a, a in b,
                a.startswith(b) or b.startswith(a), a.endswith(b) or b.endswith(a),
                2 <= len(surfaces[i]) <= 12 and surfaces[i].isupper(),
                2 <= len(surfaces[j]) <= 12 and surfaces[j].isupper(),
            ])
            pairs.append((i, j))
            labels.append(label)
            legal.append(mask)
            nesting.append(nest)
            distance_bin.append(bisect_left((0, 5, 15, 30, 80), gap))
            context.append((max(0, min(h_start, t_start) - 24),
                            min(len(offsets) - 1, max(h_end, t_end) + 24)))

    adjacency /= np.maximum(adjacency.sum(axis=-1, keepdims=True), 1)
    count = len(pairs)
    return Document(
        doc_id, nodes, surfaces, make_windows(encoded["input_ids"], tokenizer), tuple(token_ix),
        kinds, adjacency, np.asarray(pairs, dtype=np.int64).reshape(count, 2),
        np.asarray(labels, dtype=np.int64), np.asarray(legal, dtype=bool).reshape(count, len(RELATIONS)),
        np.asarray(features, dtype=np.float32).reshape(count, FEATURE_DIM),
        np.asarray(nesting, dtype=np.int64), np.asarray(distance_bin, dtype=np.int64),
        np.asarray(context, dtype=np.int64).reshape(count, 2), gold,
    )


def prepare_documents(root, split, tokenizer, schema, limit=None, reference=None):
    texts, entities, gold = load_split(root, split)
    ids = sorted(entities)
    if limit is not None:
        ids = random.Random(42).sample(ids, min(len(ids), limit))
    docs = []
    for doc_id in tqdm(ids, desc=f"Подготовка {split}", mininterval=15):
        text = (texts / f"{doc_id}.txt").read_bytes().decode("utf-8")
        docs.append(build_document(doc_id, text, entities[doc_id], gold[doc_id], tokenizer, schema,
                                   None if reference is None else reference[len(docs)]))
    return docs


def dataset_stats(docs):
    gold_total = sum(len(doc.gold) for doc in docs)
    possible = 0
    for doc in docs:
        pair_index = {(doc.mentions[i], doc.mentions[j]): k for k, (i, j) in enumerate(doc.pairs)}
        possible += sum((head, tail) in pair_index and doc.legal[pair_index[head, tail], rel]
                        for head, tail, rel in doc.gold)
    return {"docs": len(docs), "unique_relations": gold_total,
            "candidates": sum(len(d.pairs) for d in docs),
            "candidate_recall": float(possible / max(1, gold_total))}


def tensor(array, device):
    return torch.as_tensor(array, device=device)


def relu_block(input_width, output_width, dropout):
    return nn.Sequential(nn.Linear(input_width, output_width), nn.LayerNorm(output_width),
                         nn.GELU(), nn.Dropout(dropout))


class RelationalGraphLayer(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.bases = nn.Parameter(torch.empty(4, width, width))
        self.coeff = nn.Parameter(torch.empty(EDGE_TYPES, 4))
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        for basis in self.bases:
            nn.init.xavier_uniform_(basis)
        nn.init.xavier_uniform_(self.coeff)

    def forward(self, states, adjacency):
        neighbor_means = adjacency @ states
        basis_inputs = (self.coeff.T @ neighbor_means.flatten(1)).reshape(
            len(self.bases), len(states), states.shape[-1])
        update = torch.bmm(basis_inputs, self.bases).sum(dim=0)
        return states + self.dropout(F.gelu(self.norm(update)))


class GraphRE(nn.Module):
    def __init__(self, encoder, encoder_width, variant, depth=3, width=256, dropout=0.15):
        super().__init__()
        self.encoder = encoder
        self.variant = variant
        self.kind_embedding = nn.Embedding(len(ENTITY_TYPES), 32)
        self.types_embedding = nn.Embedding(len(ENTITY_TYPES) ** 2, 32)
        self.nesting_embedding = nn.Embedding(5, 12)
        self.distance_embedding = nn.Embedding(6, 12)
        self.features = relu_block(FEATURE_DIM, 32, dropout)
        self.node_projection = relu_block(3 * encoder_width + 32, width, dropout)
        self.graph = nn.ModuleList(RelationalGraphLayer(width, dropout) for _ in range(depth))
        head_width = 4 * width + 64 + 32 + 12 + 12 + 32
        if variant == "pair_attention":
            self.query = nn.Linear(4 * width, 96, bias=False)
            self.keys_values = nn.Linear(encoder_width, 192, bias=False)
            head_width += 96
        self.classifier = nn.Sequential(
            relu_block(head_width, 512, dropout), relu_block(512, 512, dropout),
            nn.Linear(512, len(RELATIONS)),
        )

    @staticmethod
    def encode_tokens(encoder, doc, device, pad_id):
        starts, windows = doc.windows
        length = min(MAX_TOKENS, math.ceil(max(map(len, windows)) / 8) * 8)
        ids = np.full((len(windows), length), pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        total = starts[-1] + len(windows[-1]) - 2
        chosen_windows = np.zeros(total, dtype=np.int64)
        chosen_positions = np.zeros(total, dtype=np.int64)
        best_context = np.full(total, -1, dtype=np.int64)
        for i, (start, window) in enumerate(zip(starts, windows)):
            ids[i, :len(window)] = window
            mask[i, :len(window)] = 1
            pos = np.arange(len(window) - 2)
            ix = start + pos
            context = np.minimum(pos, len(pos) - 1 - pos)
            better = context > best_context[ix]
            best_context[ix[better]] = context[better]
            chosen_windows[ix[better]] = i
            chosen_positions[ix[better]] = pos[better] + 1
        output = encoder(input_ids=tensor(ids, device),
                         attention_mask=tensor(mask, device)).last_hidden_state
        return output[tensor(chosen_windows, device), tensor(chosen_positions, device)]

    @staticmethod
    def pool_mentions(tokens, doc):
        starts, ends = np.asarray(doc.token_ix, dtype=np.int64).T
        positions = starts[:, None] + np.arange(int((ends - starts).max()) + 1)
        inside = positions <= ends[:, None]
        safe_positions = np.minimum(positions, len(tokens) - 1)
        span_tokens = tokens[tensor(safe_positions, tokens.device)]
        pooled = span_tokens.masked_fill(~tensor(inside, tokens.device)[..., None], -torch.inf).amax(dim=1)
        return torch.cat((tokens[tensor(starts, tokens.device)],
                          tokens[tensor(ends, tokens.device)], pooled), dim=-1)

    def forward(self, doc, indices, cached, device, pad_id, pair_chunk=512):
        if cached is None:
            tokens = self.encode_tokens(self.encoder, doc, device, pad_id)
            pooled = self.pool_mentions(tokens, doc)
        else:
            pooled = cached.to(device=device, dtype=torch.float32)
            tokens = None

        kinds = tensor(doc.kinds, device)
        kind_vectors = self.kind_embedding(kinds)
        states = self.node_projection(torch.cat((pooled, kind_vectors), dim=-1))
        adjacency = tensor(doc.adjacency, device)
        for layer in self.graph:
            states = layer(states, adjacency)

        if tokens is not None and self.variant == "pair_attention":
            keys, values = self.keys_values(tokens).chunk(2, dim=-1)
            positions = torch.arange(len(tokens), device=device)

        outputs = []
        for offset in range(0, len(indices), pair_chunk):
            ids = indices[offset:offset + pair_chunk]
            head, tail = tensor(doc.pairs[ids], device).unbind(dim=-1)
            h, t = states[head], states[tail]
            pair = torch.cat((h, t, (h - t).abs(), h * t), dim=-1)
            extra = [
                kind_vectors[head], kind_vectors[tail],
                self.types_embedding(kinds[head] * len(ENTITY_TYPES) + kinds[tail]),
                self.nesting_embedding(tensor(doc.nesting[ids], device)),
                self.distance_embedding(tensor(doc.distance_bin[ids], device)),
                self.features(tensor(doc.features[ids], device)),
            ]
            if self.variant == "pair_attention":
                query = self.query(pair)
                scores = (query @ keys.T) * (query.shape[-1] ** -0.5)
                low, high = tensor(doc.context[ids], device).unbind(dim=-1)
                valid = (positions >= low[:, None]) & (positions <= high[:, None])
                weights = scores.float().masked_fill(~valid, -torch.inf).softmax(dim=-1)
                extra.append(weights.to(values.dtype) @ values)
            outputs.append(self.classifier(torch.cat((pair, *extra), dim=-1)))
        return torch.cat(outputs, dim=0)


def amp(device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


@dataclass
class Scores:
    labels: tuple
    margins: tuple


@torch.no_grad()
def score_documents(model, docs, embeddings, tokenizer, device):
    model.eval()
    labels, margins = [], []
    for doc in docs:
        if not len(doc.pairs):
            labels.append(np.empty(0, dtype=np.int64))
            margins.append(np.empty(0, dtype=np.float32))
            continue
        cached = embeddings.get(doc.doc_id)
        with amp(device):
            output = model(doc, np.arange(len(doc.pairs)), cached, device, tokenizer.pad_token_id)
        output = output.float()
        if not torch.isfinite(output).all():
            raise FloatingPointError(f"Nonfinite dev/test logits: {doc.doc_id}")
        positive = output[:, 1:].masked_fill(~tensor(doc.legal[:, 1:], device), -torch.inf)
        best, chosen = positive.max(dim=-1)
        labels.append((chosen + 1).cpu().numpy())
        margins.append((best - output[:, 0]).cpu().numpy())
    return Scores(tuple(labels), tuple(margins))


def per_document_counts(docs, scores, threshold, subset="all"):
    counts = np.zeros((len(docs), 3, len(RELATIONS)), dtype=np.int64)
    for i, (doc, labels, margins) in enumerate(zip(docs, scores.labels, scores.margins)):
        def selected(head, tail):
            return subset == "all" or bool(nesting_kind(head, tail)) == (subset == "nested")

        for head, tail, relation in doc.gold:
            if selected(head, tail):
                counts[i, 0, relation] += 1
        for j in np.flatnonzero(margins >= threshold):
            head, tail = (doc.mentions[k] for k in doc.pairs[j])
            if selected(head, tail):
                label = labels[j]
                counts[i, 1, label] += 1
                counts[i, 2, label] += (head, tail, label) in doc.gold
    return counts[:, :, 1:]


def safe_ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def summarize_counts(counts):
    gold, pred, true = counts.sum(axis=0)
    f1 = safe_ratio(2 * true, gold + pred)
    return {
        "macro_f1": float(f1.mean()),
        "micro_f1": float(2 * true.sum() / max(1, (gold + pred).sum())),
        "per_relation": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f),
                   "support": int(n)}
            for name, p, r, f, n in zip(RELATIONS[1:], safe_ratio(true, pred),
                                         safe_ratio(true, gold), f1, gold)
        },
    }


def calibrate(docs, scores):
    thresholds = np.linspace(-4, 9, 105)
    golden = np.zeros(len(RELATIONS), dtype=np.int64)
    for doc in docs:
        for _, _, relation in doc.gold:
            golden[relation] += 1

    all_labels = np.concatenate(scores.labels)
    all_margins = np.concatenate(scores.margins)
    is_correct = np.fromiter(
        ((doc.mentions[head], doc.mentions[tail], label) in doc.gold
         for doc, labels in zip(docs, scores.labels)
         for (head, tail), label in zip(doc.pairs, labels)),
        dtype=bool, count=len(all_labels),
    )
    curves = []
    for relation in range(1, len(RELATIONS)):
        matches = all_labels == relation
        margins = np.sort(all_margins[matches])
        true_margins = np.sort(all_margins[matches & is_correct])
        predicted = len(margins) - np.searchsorted(margins, thresholds, side="left")
        true = len(true_margins) - np.searchsorted(true_margins, thresholds, side="left")
        curves.append(safe_ratio(2 * true, predicted + golden[relation]))
    mean = np.asarray(curves).mean(axis=0)
    peak = mean.max()
    tied = np.flatnonzero(np.isclose(mean, peak, rtol=0, atol=1e-12))
    best = tied[np.argmin(np.abs(thresholds[tied]))]
    return float(thresholds[best]), float(mean[best])


def bootstrap_interval(counts, draws=1000):
    rng = np.random.default_rng(42)
    sampled = counts[rng.integers(0, len(counts), (draws, len(counts)))].sum(axis=1)
    gold, pred, true = np.moveaxis(sampled, 1, 0)
    values = safe_ratio(2 * true, gold + pred).mean(axis=-1)
    return np.quantile(values, [0.025, 0.975]).tolist()


def dump_predictions(docs, scores, threshold, path):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        for doc, labels, margins in zip(docs, scores.labels, scores.margins):
            for j in np.flatnonzero(margins >= threshold):
                i_head, i_tail = doc.pairs[j]
                head, tail = doc.mentions[i_head], doc.mentions[i_tail]
                writer.writerow((doc.doc_id, RELATIONS[labels[j]], doc.surfaces[i_head],
                                 f"{head.start}-{head.end}", head.kind, doc.surfaces[i_tail],
                                 f"{tail.start}-{tail.end}", tail.kind))
    temporary.replace(path)


def summarize_predictions(docs, scores, threshold):
    counts = per_document_counts(docs, scores, threshold)
    result = summarize_counts(counts)
    result["macro_ci95"] = bootstrap_interval(counts)
    for subset in ("nested", "disjoint"):
        result[f"{subset}_micro_f1"] = summarize_counts(
            per_document_counts(docs, scores, threshold, subset))["micro_f1"]
    return result


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_indices(doc, rng, neg_ratio=10):
    positive = np.flatnonzero(doc.pair_labels != 0)
    negative = np.flatnonzero(doc.pair_labels == 0)
    count = min(len(negative), neg_ratio * max(len(positive), 2))
    if count < len(negative):
        nested = doc.nesting[negative] != 0
        same_sentence = doc.features[negative, 16] == 1
        close = doc.distance_bin[negative] <= 3
        weights = 1.0 + 2.5 * nested + 1.5 * same_sentence + 1.0 * close
        negative = rng.choice(negative, count, replace=False, p=weights / weights.sum())
    return rng.permutation(np.concatenate((positive, negative)))


def loss_weights(docs, device):
    labels = np.concatenate([doc.pair_labels for doc in docs])
    frequency = np.bincount(labels, minlength=len(RELATIONS))[1:].astype(float)
    smooth = np.maximum(frequency, 1)
    weights = np.clip((np.median(smooth) / smooth) ** 0.28, 0.55, 2.0)
    return tensor(np.r_[0.75, weights].astype(np.float32), device)


def set_lr(optimizer, step):
    scale = min((step + 1) / 160, 1.0) * max(0.25, 0.98 ** (step / 100))
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * scale
