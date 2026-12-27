"""Verify the completed V100 run offline. Requires NumPy, no CUDA, weights or dataset."""

import ast
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from crossval.design import PAIRS, SHUFFLE, jobs
from crossval.report import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "results" / "cv_435"
ARCHIVE = OUT / "BioNNE_CV.zip"
TABLES = ("by_fold", "by_seed", "oof", "paired", "classes")


def check(ok, where):
    if not ok:
        raise ValueError(f"Verification failed: {where}")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8-sig"))))


def save(name, data):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def verify_rows(z, name, expected):
    actual = rows(z, name)
    check(len(actual) == len(expected), name)
    for i, (row, values) in enumerate(zip(actual, expected), 2):
        check(row.keys() == values.keys(), name + " columns")
        for k, v in values.items():
            ok = row[k] == v if isinstance(v, str) else np.isclose(float(row[k]), v, atol=1e-10, rtol=0)
            check(ok, f"{name} row {i}, {k}")


def verify_plan(p):
    check(not p["smoke"] and not p["cpu"] and p["shuffle"] == SHUFFLE, "run type")
    check(p["jobs"] == [j for f in range(1, 6) for j in jobs(f)], "scheduled jobs")
    check(p["comparisons"] == list(map(list, PAIRS)), "comparisons")
    for name, key in [("inputs", "sources"), ("texts", "texts")]:
        check(p[key] == json.loads((ROOT / "crossval" / (name + ".json")).read_bytes()), name)
    for name, h in p["sources"].items():
        if not name.startswith("work/"):
            check(digest((ROOT / name).read_bytes()) == h, name)
    code = {f.name: digest(f.read_bytes()) for f in (ROOT / "crossval").glob("*.py")}
    check(p["code"] == code, "crossval sources")
    fs = p["folds"]
    dev = set(fs[0]["dev"])
    ids = [d for f in fs for d in f["holdout"]]
    check(len(fs) == 5 and len(set(ids)) == len(ids) == 715, "unique held-out IDs")
    check(len(dev) == 50 and dev.isdisjoint(ids), "dev")
    check(p["excluded"] == ["27030325_ru"] and p["excluded"][0] in dev, "excluded ID")
    shuffled = sorted(ids)
    random.Random(SHUFFLE).shuffle(shuffled)
    for i, f in enumerate(fs):
        check(f["fold"] == i + 1 and f["dev"] == sorted(dev), "fold/dev")
        check(f["holdout"] == sorted(shuffled[i::5]), "holdout")
        check(f["train"] == sorted(set(ids) - set(f["holdout"])), "training complement")


def f1(x):
    # Last two axes are (gold, predictions, true positives) and the 14 labels.
    den = x[..., 0, :] + x[..., 1, :]
    return np.divide(2.0 * x[..., 2, :], den, out=np.zeros_like(den, float), where=den > 0)


def micro(x):
    return f1(x.sum(axis=-1, keepdims=True))[..., 0]


def read_run(z, cfg, ids):
    name = cfg["name"]
    prefix = "jobs/" + name + "/"
    meta = json.loads(z.read(prefix + "finished.json"))
    raw, data = (z.read(prefix + k) for k in ("summary.json", "oof.npz"))
    check(meta["job"] == name and meta["summary_sha256"] == digest(raw), name)
    check(meta["oof_sha256"] == digest(data), name)
    s = json.loads(raw)
    hist, best = s["history"], s["best"]
    check(s["config"] == cfg and hist[best["epoch"] - 1] == best, name)
    check(best["f1"] >= max(e["f1"] for e in hist) - 1e-8, name + " best dev")
    check(meta["threshold"] == best["threshold"], name + " threshold")
    check(all(np.isfinite(e["loss"]) for e in hist), name + " loss")
    with np.load(io.BytesIO(data), allow_pickle=False) as d:
        check(d["ids"].tolist() == ids, name + " held-out IDs")
        x = np.stack([d[k] for k in ("counts", "nested", "zero")])
    check(x.shape == (3, 143, 3, 14) and x.dtype.kind in "iu", name + " shape")
    x = x.astype(np.int64)
    check((x[1] <= x[0]).all() and (x[0, :, 0] == x[2, :, 0]).all(), name + " subsets")
    for v in (*x, x[0] - x[1]):
        check((v >= 0).all() and (v[:, 2:3] <= v[:, :2]).all(), name + " counters")
    total = x[0].sum(0)
    macro, mi = f1(total).mean(), micro(total)
    np.testing.assert_allclose([macro, mi], [meta["macro"], meta["micro"]], atol=1e-12, rtol=0)
    bench = meta.get("benchmark", {})
    check(bool(bench) == cfg["bench"], name + " benchmark")
    if bench:
        check(bench["calls"] == 150 and bench["params"] == s["params"], name + " calls")
    result = dict(job=name, fold=cfg["fold"], family=cfg["family"], seed=cfg["seed"],
                  epochs=len(hist), best_epoch=best["epoch"], dev_f1=best["f1"],
                  threshold=best["threshold"], heldout_macro=macro, heldout_micro=mi,
                  params=s["params"], p50_ms=bench.get("p50_ms", ""), p95_ms=bench.get("p95_ms", ""),
                  skipped=sum(e["skipped"] for e in hist), train_seconds=sum(e["seconds"] for e in hist))
    return x, result, {e["docs"] for e in hist}


def analyze(z, plan):
    # Read the label order without importing torch.
    labels = next(ast.literal_eval(t.value)[1:] for t in ast.parse((ROOT / "core.py").read_bytes()).body
                  if isinstance(t, ast.Assign) and getattr(t.targets[0], "id", None) == "RELATIONS")
    runs = defaultdict(lambda: defaultdict(list))
    docs = defaultdict(set)
    raw, summary, per_seed, classes, pairs, by_fold = [], [], [], [], [], []
    for cfg in plan["jobs"]:
        fold = cfg["fold"]
        x, row, n = read_run(z, cfg, plan["folds"][fold - 1]["holdout"])
        raw.append(row)
        docs[fold].update(n)
        runs[cfg["family"]][cfg["seed"]].append(x)
    verify_rows(z, "by_fold", raw)
    frames, gold = {}, None
    for family, group in runs.items():
        seeds = sorted(group)
        # Concatenate document axes across the five folds before computing any pooled F1.
        a = np.stack([np.concatenate(group[s], axis=1) for s in seeds])
        if gold is None:
            gold = a[0, :, :, 0, :]
        check((a[:, :, :, 0, :] == gold).all(), family + " shared gold")
        frames[family] = a[:, 0]
        counts, nested, zero = a.sum(axis=2).transpose(1, 0, 2, 3)
        scores = f1(counts)
        macro = scores.mean(axis=1)
        for i, seed in enumerate(seeds):
            per_seed.append(dict(family=family, seed=seed, n_docs=715,
                                 oof_macro=macro[i], oof_micro=micro(counts[i])))
        bench = [r for r in raw if r["family"] == family and r["p50_ms"] != ""]
        summary.append(dict(family=family, seeds=len(seeds), n_docs=715, oof_macro=macro.mean(),
                            sd=macro.std(ddof=1), oof_micro=micro(counts).mean(),
                            nested_micro=micro(nested).mean(), disjoint_micro=micro(counts - nested).mean(),
                            fixed_zero_macro=f1(zero).mean(), p50_ms=np.mean([r["p50_ms"] for r in bench]),
                            p95_ms=np.mean([r["p95_ms"] for r in bench])))
        for j, label in enumerate(labels):
            classes.append(dict(family=family, relation=label, support=counts[0, 0, j], f1=scores[:, j].mean()))
        for i in range(5):
            values = [f1(group[s][i][0].sum(0)).mean() for s in seeds]
            by_fold.append(dict(family=family, fold=i + 1, seeds=len(values), mean_macro=np.mean(values)))
    for i, (a, b) in enumerate(PAIRS):
        pairs.append(dict(family=a, reference=b, **paired(frames[a], frames[b], i < 3)))
    for name, expected in zip(TABLES[1:], (per_seed, summary, pairs, classes)):
        verify_rows(z, name, expected)
    # Win counts are descriptive. The same training documents recur across folds.
    scores = {(r["family"], r["fold"], r["seed"]): r["heldout_macro"] for r in raw}
    labels_f1 = {(r["family"], r["relation"]): r["f1"] for r in classes}
    diagnostic = []
    additional = [("kd42", "hard_d0"), ("mix_t1_a75", "kd42"), ("mix_t1_a75", "hard")]
    for a, b in [*PAIRS, *additional]:
        delta = [100 * (scores[a, i, s] - scores[b, i, s]) for i in range(1, 6) for s in runs[a]]
        diagnostic.append(dict(family=a, reference=b, fold_seed_pairs=len(delta),
                               wins=sum(d > 0 for d in delta), min_pp=min(delta), max_pp=max(delta),
                               classes_improved=sum(labels_f1[a, k] > labels_f1[b, k] for k in labels)))
    save("diagnostics", diagnostic)
    extra = []
    for a, b in additional:
        extra.append(dict(family=a, reference=b, **paired(frames[a], frames[b], True)))
    save("exploratory", extra)
    save("fold_means", by_fold)
    return dict(jobs=len(raw), epochs=sum(r["epochs"] for r in raw), skipped=sum(r["skipped"] for r in raw),
                train_docs_with_pairs_by_fold={k: sorted(v) for k, v in docs.items()},
                families=len(summary), pooled_runs=len(per_seed), holdout_docs_per_run=gold.shape[1],
                gold_relations=int(gold[0].sum()), benchmarks=sum(r["p50_ms"] != "" for r in raw),
                verified_tables=list(TABLES))


def main():
    h = digest(ARCHIVE.read_bytes())
    check(h + "  cv_435/BioNNE_CV.zip" in (OUT.parent / "SHA256SUMS").read_text().splitlines(), "archive")
    with zipfile.ZipFile(ARCHIVE) as z:
        check(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "ZIP")
        p = json.loads(z.read("plan.json"))
        status = json.loads(z.read("status.json"))
        check(status["state"] == "complete" and status["completed"] == status["total"] == 435, "status")
        verify_plan(p)
        result = dict(sha256=h, elapsed_minutes=status["elapsed_minutes"], **analyze(z, p))
        gpu = rows(z, "gpu")
        result["gpu_samples"] = len(gpu)
        for k in ("temp_c", "watts", "used_mib", "gpu_pct", "disk_free_gib", "limit_w"):
            v = [float(r[k]) for r in gpu]
            result[k] = dict(min=min(v), mean=round(float(np.mean(v)), 3), max=max(v), last=v[-1])
        for name in [*(k + ".csv" for k in TABLES), "environment.json", "status.json"]:
            (OUT / name).write_bytes(z.read(name))
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    (OUT / "verification.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
