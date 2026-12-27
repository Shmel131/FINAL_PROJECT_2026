"""Verify the frozen test export from raw predictions and gold annotations."""

import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict

import numpy as np

import core as c
from .analyze_v100 import keys
from night.final import PAIRS, SPEC, TEST_FILES, design
from night.plan import ROOT, read, table

OUT = ROOT.parent / "results" / "final_eval"


def micro(a):
    g, p, t = a.sum(axis=(0, 2))
    return 2 * t / max(1, g + p)


def reconstruct(gold, pred, docs):
    buckets = np.zeros((2, len(docs), 3, 14), dtype=np.int64)
    for index, relations in enumerate((gold, pred, gold & pred)):
        for doc, x, a, y, b, rel in relations:
            nested = bool(c.nesting_kind(c.parse_mention(x, a), c.parse_mention(y, b)))
            buckets[int(nested), docs[doc], index, c.REL_ID[rel] - 1] += 1
    return buckets


def intervals(a, b):
    # Each draw uses exactly the same documents (or the same seed indices) in both arms.
    rng = np.random.default_rng(20261215)
    n, docs = a.shape[:2]
    d = np.stack([a, b]).astype(float)

    # Batch the resampling to avoid copying document tensors once per draw.
    def metric(x):
        g, p, t = np.moveaxis(x, -2, 0)
        return c.safe_ratio(2 * t, g + p).mean(axis=-1)

    delta = 100 * np.subtract(*metric(d.sum(axis=2)))
    lo, hi = np.percentile(rng.choice(delta, (20000, n)).mean(1), [2.5, 97.5])
    values = []
    for _ in range(40):
        weights = rng.multinomial(docs, np.full(docs, 1 / docs), size=500).astype(float)
        scores = metric(
            (weights @ d.transpose(2, 0, 1, 3, 4).reshape(docs, -1)).reshape(500, 2, n, 3, 14)
        )
        values.extend(100 * (scores[:, 0] - scores[:, 1]).mean(axis=-1))
    low, high = np.percentile(values, [2.5, 97.5])
    return dict(
        delta_pp=delta.mean(),
        wins=int((delta > 0).sum()),
        docs_low=low,
        docs_high=high,
        seeds_low=lo if n >= 5 else "",
        seeds_high=hi if n >= 5 else "",
    )


def analyze(z):
    assert z.testzip() is None
    spec = read(SPEC)
    entries = design(spec)

    def get(f):
        return json.loads(z.read(f + ".json"))

    assert get("status") == dict(state="complete", completed=33, total=33)
    assert get("manifest") == dict(spec, test_revision=c.TEST_REVISION, test_files=TEST_FILES)
    path = ROOT / "work" / "data" / "test" / "rus-test-rel.tsv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TEST_FILES[path.name]
    with path.open(encoding="utf-8-sig") as f:
        gold = keys(f)
    docs = {d: i for i, d in enumerate(sorted({r[0] for r in gold}))}
    assert len(docs) == 154 and len(gold) == 7052

    def rows(name):
        return list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8-sig"))))

    runs = rows("comparison")
    assert set(x["job"] for x in runs) == set(entries) and len(runs) == 33
    groups = defaultdict(dict)
    for row in runs:
        name = row["job"]
        cfg, entry = entries[name]
        prefix = f"jobs/{name}/"
        rec = get(prefix + "record")
        assert all(row[k] == str(v) for k, v in rec.items()) and all(
            rec[k] == v for k, v in entry.items()
        )
        assert rec["family"] == cfg["family"] and rec["seed"] == cfg["seed"]
        data = z.read(prefix + "predictions.tsv")
        assert hashlib.sha256(data).hexdigest() == rec["predictions_sha"]
        assert hashlib.sha256(z.read(prefix + "counts.json")).hexdigest() == rec["counts_sha"]
        pred = keys(io.StringIO(data.decode("utf-8-sig")))
        disjoint, nested = reconstruct(gold, pred, docs)
        a = disjoint + nested
        np.testing.assert_array_equal(a, get(prefix + "counts"))
        m = c.summarize_counts(a)
        np.testing.assert_allclose(
            [m["macro_f1"], m["micro_f1"], micro(nested), micro(disjoint)],
            [rec[k] for k in ("test_macro", "test_micro", "nested_micro", "disjoint_micro")],
            rtol=0,
            atol=1e-12,
        )
        groups[rec["family"]][rec["seed"]] = (a, rec)

    def frame(k):
        return np.stack([v[0] for _, v in sorted(groups[k].items())])

    details = []
    summary = []
    for row in rows("families"):
        k = row["family"]
        a = frame(k)
        assert len(a) == int(row["seeds"])
        f1s = np.array([c.summarize_counts(v)["macro_f1"] for v in a])
        np.testing.assert_allclose(
            [f1s.mean(), f1s.std(ddof=1)],
            [float(row["test_macro_mean"]), float(row["sd"])],
            atol=1e-12,
            rtol=0,
        )
        summary.append(
            {
                **row,
                **{
                    m: np.mean([rec[m] for _, rec in groups[k].values()])
                    for m in ["dev_macro", "test_micro", "nested_micro", "disjoint_micro"]
                },
            }
        )
        g, p, t = np.moveaxis(a.sum(axis=1), 1, 0)
        for i, rel in enumerate(c.RELATIONS[1:]):
            details.append(
                dict(
                    family=k,
                    label=rel,
                    support=g[0, i],
                    precision=c.safe_ratio(t, p)[:, i].mean(),
                    recall=c.safe_ratio(t, g)[:, i].mean(),
                    f1=c.safe_ratio(2 * t, g + p)[:, i].mean(),
                )
            )
    comparisons = []
    assert [(r["family"], r["reference"]) for r in rows("paired")] == [tuple(p) for p in PAIRS]
    for r in rows("paired"):
        k, b = r["family"], r["reference"]
        assert groups[k].keys() == groups[b].keys()
        pair = intervals(frame(k), frame(b))
        assert abs(pair["delta_pp"] - float(r["delta_pp"])) < 1e-9 and pair["wins"] == int(
            r["wins"]
        )
        comparisons.append(dict(model=k, reference=b, seeds=len(groups[k]), **pair))
    for f in (
        "comparison.csv",
        "environment.json",
        "manifest.json",
        "status.json",
        "families.csv",
        "paired.csv",
    ):
        (OUT / f).write_bytes(z.read(f))
    table(OUT / "summary.csv", summary)
    table(OUT / "class_metrics.csv", details)
    table(OUT / "intervals.csv", comparisons)
    print("Verified 33 models, all documents, classes, scores, frozen SHA256 and thresholds.")


if __name__ == "__main__":
    with zipfile.ZipFile(OUT / "BioNNE_Final.zip") as z:
        analyze(z)
