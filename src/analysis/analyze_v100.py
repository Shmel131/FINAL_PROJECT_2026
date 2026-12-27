"""Recompute V100 aggregates from the report ZIP, preserving the document pairing."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

DEST = Path(__file__).resolve().parents[2] / "results" / "v100"


def write(name, rows):
    with (DEST / name).open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def f1(a):
    g, p, t = np.moveaxis(a, -2, 0)
    return np.divide(2 * t, g + p, out=np.zeros_like(t, dtype=float), where=(g + p) > 0)


def keys(stream):
    # Each unique directed relation is counted once.
    return {
        (
            r["document_id"],
            r["head_span"],
            r["head_type"],
            r["tail_span"],
            r["tail_type"],
            r["relation"],
        )
        for r in csv.DictReader(stream, delimiter="\t")
    }


def check_predictions(z, name, counts, labels, gold):
    pred = keys(io.StringIO(z.read(f"test/{name}/predictions.tsv").decode("utf-8-sig")))
    docs = {d: i for i, d in enumerate(sorted({k[0] for k in gold}))}
    check = np.zeros_like(counts)
    for j, pairs in enumerate([gold, pred, gold & pred]):
        for key in pairs:
            check[docs[key[0]], j, labels.index(key[-1])] += 1
    np.testing.assert_array_equal(check, counts)


def analyze(z, gold):
    def get(name):
        return json.loads(z.read(name + ".json"))

    assert get("status")["state"] == "test_complete" and z.testzip() is None
    selection = get("test_manifest")
    assert len(selection["entries"]) == 17
    DEST.mkdir(parents=True, exist_ok=True)
    for src, dst in [
        ("test_manifest.json", "test_manifest.json"),
        ("test/comparison.csv", "test.csv"),
        ("runs/comparison.csv", "dev.csv"),
        ("environment.json", "environment.json"),
    ]:
        (DEST / dst).write_bytes(z.read(src))
    raw, detail, history = {}, [], []
    for k, config in get("plan").items():
        s = get(f"runs/{k}/summary")
        assert s["signature"]["config"] == config
        if config.get("kd"):
            assert s["signature"]["teacher_sha256"] == selection["entries"]["joint_42"]["sha256"]
        for ep in s["history"]:
            history.append(dict(job=k, **ep))
        if k not in selection["entries"]:
            continue
        e = selection["entries"][k]
        assert (e["sha256"], e["threshold"], e["config"]) == (
            s["sha256"],
            s["best"]["threshold"],
            config,
        )
        m = get(f"test/{k}/metrics")
        a = np.asarray(get(f"test/{k}/counts"))
        assert a.shape == (154, 3, 14)
        assert np.isclose(f1(a.sum(0)).mean(), m["macro_f1"], atol=1e-12, rtol=0)
        assert np.isclose(f1(a.sum((0, 2))[:, None])[0], m["micro_f1"], atol=1e-12, rtol=0)
        if gold:
            check_predictions(z, k, a, list(m["per_relation"]), gold)
        for rel, data in m["per_relation"].items():
            detail.append(dict(job=k, relation=rel, **data))
        raw.setdefault(config["name"], {})[config["seed"]] = (a, s, m)
    write("history.csv", history)
    write("by_class.csv", detail)
    frames, summary, intervals, classes = {}, [], [], []
    for name, group in raw.items():
        a, s, m = zip(*(group[i] for i in sorted(group)))
        v = np.array([r["macro_f1"] for r in m])
        summary.append(
            dict(
                model=name,
                n=len(v),
                dev=np.mean([r["best"]["dev_macro_f1"] for r in s]),
                test_macro=v.mean(),
                sd=v.std(ddof=1) if len(v) > 1 else "",
                test_micro=np.mean([r["micro_f1"] for r in m]),
                nested_micro=np.mean([r["nested_micro_f1"] for r in m]),
                disjoint_micro=np.mean([r["disjoint_micro_f1"] for r in m]),
                params=s[0]["benchmark"]["params"],
                dev_p50_ms=np.mean([r["benchmark"]["p50_ms"] for r in s]),
                dev_p95_ms=np.mean([r["benchmark"]["p95_ms"] for r in s]),
            )
        )
        if len(v) > 1:
            assert sorted(group) == [42, 101, 202]
            frames[name] = np.stack(a)
    write("summary.csv", summary)
    # Bootstrap whole documents, retaining all seed and model pairs for each draw.
    W = np.random.default_rng(111).multinomial(154, np.ones(154) / 154, size=20000).astype(float)

    def boot(a):
        b = (W @ a.reshape(len(a), 154, -1)).reshape(len(a), -1, 3, 14)
        return f1(b).mean(axis=(0, 2))

    sampled = {k: boot(a) for k, a in frames.items()}
    for x, y in [("tiny_kd", "tiny"), ("tiny_kd", "joint"), ("joint", "no_graph"), ("joint", "g2")]:
        np.testing.assert_array_equal(frames[x][:, :, 0], frames[y][:, :, 0])
        delta = (f1(frames[x].sum(1)) - f1(frames[y].sum(1))) * 100
        lo, hi = np.quantile((sampled[x] - sampled[y]) * 100, [0.025, 0.975])
        intervals.append(
            dict(
                model=x,
                reference=y,
                delta_pp=delta.mean(),
                ci_low_pp=lo,
                ci_high_pp=hi,
                wins=int((delta.mean(1) > 0).sum()),
                improved_classes=int((delta.mean(0) > 0).sum()),
            )
        )
        for label, d in zip(raw[x][42][2]["per_relation"], delta.mean(0)):
            classes.append(dict(model=x, reference=y, relation=label, delta_pp=d))
    write("paired.csv", intervals)
    write("class_deltas.csv", classes)


if __name__ == "__main__":
    gold = None
    if len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8-sig", newline="") as f:
            gold = keys(f)
    with zipfile.ZipFile(sys.argv[1]) as z:
        analyze(z, gold)
