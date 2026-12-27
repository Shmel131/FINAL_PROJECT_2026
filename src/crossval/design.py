"""Predeclared splits and comparisons. This module has no CUDA dependency."""

import csv
import hashlib
import random
from pathlib import Path

from night.plan import ROOT, WORK, read

HERE = Path(__file__).resolve().parent
PINNED = HERE / "inputs.json"
FOLDS = 5
TEACHERS = (42, 101, 202)
SEEDS = (*TEACHERS, 303, 404, 505, 606)
SHUFFLE = 20261215
# family -> teacher IDs, graph depth, temperature, KD coefficient
ARMS = {
    "hard": ((), 3, 2, 0),
    "kd42": ((42,), 3, 2, 0.5),
    "mix": (TEACHERS, 3, 2, 0.5),
    "kd42_d0": ((42,), 0, 2, 0.5),
    "hard_d0": ((), 0, 2, 0),
    "mix_d0": (TEACHERS, 0, 2, 0.5),
    "kd42_d1": ((42,), 1, 2, 0.5),
    "kd42_d2": ((42,), 2, 2, 0.5),
    "kd101": ((101,), 3, 2, 0.5),
    "kd202": ((202,), 3, 2, 0.5),
    "kd42_t1_a75": ((42,), 3, 1, 0.75),
    "mix_t1_a75": (TEACHERS, 3, 1, 0.75),
}
PAIRS = [
    ("kd42", "hard"),
    ("kd42", "kd42_d0"),
    ("mix", "kd42"),
    ("mix", "hard"),
    ("mix", "mix_d0"),
    ("hard", "hard_d0"),
    ("kd101", "hard"),
    ("kd202", "hard"),
    ("kd42", "kd42_d1"),
    ("kd42", "kd42_d2"),
    ("mix_t1_a75", "kd42_t1_a75"),
    ("mix_t1_a75", "mix"),
    ("kd42_t1_a75", "kd42"),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def documents(data, split):
    path = data / split
    with (path / f"rus-{split}-ent.tsv").open(encoding="utf-8-sig") as f:
        ids = sorted({r["document_id"] for r in csv.DictReader(f, delimiter="\t")})
    return {d: (path / "texts" / (d + ".txt")).read_text(encoding="utf-8") for d in ids}


def partition(train, dev, n=FOLDS):
    blocked = {fingerprint(t) for t in dev.values()}
    ids = []
    excluded = []
    for d, t in sorted(train.items()):
        h = fingerprint(t)
        if d in dev or h in blocked:
            excluded.append(d)
            continue
        ids.append(d)
        blocked.add(h)
    random.Random(SHUFFLE).shuffle(ids)
    folds = []
    for i in range(n):
        holdout = sorted(ids[i::n])
        folds.append(
            {
                "fold": i + 1,
                "train": sorted(set(ids) - set(holdout)),
                "holdout": holdout,
                "dev": sorted(dev),
            }
        )
    return folds, excluded


def jobs(fold, smoke=False):
    items = []
    for seed in TEACHERS:
        items.append(
            dict(
                name=f"f{fold}_joint_s{seed}",
                fold=fold,
                family="joint",
                seed=seed,
                teachers=[],
                depth=3,
                temperature=2,
                alpha=0,
                epochs=1 if smoke else 12,
                patience=3,
                phase="solo",
                bench=seed == 42,
                retain=False,
            )
        )
    for seed in SEEDS[:1] if smoke else SEEDS:
        for k, (family, (teachers, depth, temp, alpha)) in enumerate(ARMS.items()):
            if smoke and k >= 4:
                break
            solo = seed == 42 and (not smoke or k == 0)
            items.append(
                dict(
                    name=f"f{fold}_{family}_s{seed}",
                    fold=fold,
                    family=family,
                    seed=seed,
                    teachers=list(teachers),
                    depth=depth,
                    temperature=temp,
                    alpha=alpha,
                    epochs=1 if smoke else 24,
                    patience=5,
                    phase="solo" if solo else "dual",
                    bench=solo,
                    retain=not smoke
                    and fold == 1
                    and seed == 42
                    and family in ("hard", "kd42", "mix"),
                )
            )
    return items


def build(smoke=False, cpu=False):
    data = WORK / "data"
    for rel, digest in read(PINNED).items():
        if sha(ROOT / rel) != digest:
            raise ValueError(f"Вход изменился: {rel}")
    train, dev = documents(data, "train"), documents(data, "dev")
    folds, excluded = partition(train, dev)
    if (
        len(train) != 716
        or len(dev) != 50
        or excluded != ["27030325_ru"]
        or any(len(f["holdout"]) != 143 for f in folds)
    ):
        raise ValueError("Изменились разбиение или состав корпуса")
    text_hashes = {
        s: hashlib.sha256(
            "".join(
                d + "|" + hashlib.sha256(t.encode()).hexdigest() for d, t in texts.items()
            ).encode()
        ).hexdigest()
        for s, texts in [("train", train), ("dev", dev)]
    }
    if text_hashes != read(HERE / "texts.json"):
        raise ValueError("Изменились исходные тексты")
    for folder, files in read(ROOT / "weights.json").items():
        for name, digest in files.items():
            if sha(WORK / "models" / folder / name) != digest:
                raise ValueError("Неверная контрольная сумма: " + name)
    if smoke:
        f = folds[0]
        folds = [dict(fold=1, train=f["train"][:3], holdout=f["holdout"][:2], dev=f["dev"][:2])]
    ordered = [job for f in folds for job in jobs(f["fold"], smoke)]
    return dict(
        version=1,
        smoke=smoke,
        cpu=cpu,
        shuffle=SHUFFLE,
        excluded=excluded,
        folds=folds,
        sources=read(PINNED),
        texts=text_hashes,
        code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        jobs=ordered,
        comparisons=[list(pair) for pair in PAIRS],
    )
