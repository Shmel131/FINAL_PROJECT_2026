"""Pool held-out counts per seed first. Never rank individual folds as independent models."""

import zipfile
from collections import defaultdict

import numpy as np

from night.plan import read, table

from .design import sha


def f1(counts):
    g, p, t = np.moveaxis(counts, -2, 0)
    return np.divide(2 * t, g + p, out=np.zeros_like(t, dtype=float), where=g + p > 0)


def micro(a):
    return f1(a.sum(axis=-1, keepdims=True))[..., 0]


def completed(root, spec, verify=False):
    done = {}
    for cfg in spec["jobs"]:
        name = cfg["name"]
        path = root / "jobs" / name
        if not (path / "finished.json").exists():
            continue
        f = read(path / "finished.json")
        if verify:
            if (
                f["job"] != name
                or sha(path / "oof.npz") != f["oof_sha256"]
                or sha(path / "summary.json") != f["summary_sha256"]
            ):
                raise ValueError("Corrupt results for " + name)
            s = read(path / "summary.json")
            if cfg != s["config"] or (cfg["retain"] and sha(path / "best.pt") != s["sha256"]):
                raise ValueError("Config or saved weights changed: " + name)
        done[name] = f
    return done


def paired(a, b, primary):
    # input axes: seed, held-out document, counter, class
    delta = 100 * (f1(a.sum(1)).mean(-1) - f1(b.sum(1)).mean(-1))
    result = dict(
        delta_pp=delta.mean(),
        wins=int((delta > 0).sum()),
        seeds=len(delta),
        seed_low="",
        seed_high="",
        doc_low="",
        doc_high="",
    )
    if len(delta) > 1:
        rng = np.random.default_rng(20261215)
        result["seed_low"], result["seed_high"] = np.percentile(
            rng.choice(delta, (20000, len(delta))).mean(axis=1), [2.5, 97.5]
        )
        if primary:
            # Resample documents in matched pairs, keeping seed models fixed.
            n = a.shape[1]
            x = np.stack([a, b]).transpose(2, 0, 1, 3, 4).reshape(n, -1).astype(float)
            draws = []
            for _ in range(20):
                w = rng.multinomial(n, np.full(n, 1 / n), size=250).astype(float)
                v = f1((w @ x).reshape(250, 2, len(delta), 3, 14)).mean(axis=(2, 3))
                draws.extend(100 * (v[:, 0] - v[:, 1]))
            result["doc_low"], result["doc_high"] = np.percentile(draws, [2.5, 97.5])
    return result


def aggregate(root, spec):
    from core import RELATIONS

    done = completed(root, spec, verify=True)
    if len(done) != len(spec["jobs"]):
        raise ValueError("Need all folds for the pooled scores")
    groups = defaultdict(lambda: defaultdict(dict))
    raw, summary, pairs, bylabel, perseed = [], [], [], [], []
    ids = [i for f in spec["folds"] for i in f["holdout"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Document counted twice")
    for cfg in spec["jobs"]:
        name = cfg["name"]
        folder = root / "jobs" / name
        f = done[name]
        s = read(folder / "summary.json")
        with np.load(folder / "oof.npz", allow_pickle=False) as z:
            if z["ids"].tolist() != spec["folds"][cfg["fold"] - 1]["holdout"]:
                raise ValueError(name)
            arr = np.stack([z["counts"], z["nested"], z["zero"]]).astype(np.int32)
        if (
            arr.shape != (3, len(spec["folds"][cfg["fold"] - 1]["holdout"]), 3, 14)
            or (arr < 0).any()
            or (arr[1] > arr[0]).any()
        ):
            raise ValueError("Invalid counters for " + name)
        if not np.isclose(f1(arr[0].sum(0)).mean(), f["macro"], rtol=0, atol=1e-12):
            raise ValueError("Metric mismatch: " + name)
        groups[cfg["family"]][cfg["seed"]][cfg["fold"]] = arr
        bench = f.get("benchmark", {})
        raw.append(
            dict(
                job=name,
                fold=cfg["fold"],
                family=cfg["family"],
                seed=cfg["seed"],
                epochs=len(s["history"]),
                best_epoch=s["best"]["epoch"],
                dev_f1=s["best"]["f1"],
                threshold=f["threshold"],
                heldout_macro=f["macro"],
                heldout_micro=f["micro"],
                params=s["params"],
                p50_ms=bench.get("p50_ms", ""),
                p95_ms=bench.get("p95_ms", ""),
                skipped=sum(e["skipped"] for e in s["history"]),
                train_seconds=sum(e["seconds"] for e in s["history"]),
            )
        )
    frames = {}
    gold = None
    for family, runs in groups.items():
        seeds = sorted(runs)
        data = np.stack(
            [np.concatenate([runs[s][f["fold"]] for f in spec["folds"]], axis=1) for s in seeds]
        )
        # S x 3 variants x N docs x 3 counters x 14 classes
        frames[family] = data[:, 0]
        if gold is None:
            gold = data[0, 0, :, 0, :]
        if not np.all(data[:, 0, :, 0, :] == gold):
            raise ValueError("Inconsistent gold")
        all_scores, nested, zero = np.moveaxis(data.sum(axis=2), 1, 0)
        macro = f1(all_scores).mean(axis=1)
        for i, s in enumerate(seeds):
            perseed.append(
                dict(
                    family=family,
                    seed=s,
                    n_docs=len(ids),
                    oof_macro=macro[i],
                    oof_micro=micro(all_scores)[i],
                )
            )
        bench = [r for r in raw if r["family"] == family and r["p50_ms"] != ""]
        summary.append(
            dict(
                family=family,
                seeds=len(runs),
                n_docs=len(ids),
                oof_macro=macro.mean(),
                sd=macro.std(ddof=1) if len(seeds) > 1 else "",
                oof_micro=micro(all_scores).mean(),
                nested_micro=micro(nested).mean(),
                disjoint_micro=micro(all_scores - nested).mean(),
                fixed_zero_macro=f1(zero).mean(),
                p50_ms=np.mean([r["p50_ms"] for r in bench]) if bench else "",
                p95_ms=np.mean([r["p95_ms"] for r in bench]) if bench else "",
            )
        )
        for label, n, v in zip(RELATIONS[1:], all_scores[0, 0], f1(all_scores).mean(0)):
            bylabel.append(dict(family=family, relation=label, support=n, f1=v))
    for i, (a, b) in enumerate(spec["comparisons"]):
        if spec["smoke"] and (a not in frames or b not in frames):
            continue
        if groups[a].keys() != groups[b].keys():
            raise ValueError("Unpaired seeds")
        pairs.append(dict(family=a, reference=b, **paired(frames[a], frames[b], i < 3)))
    for name, rows in [
        ("by_fold", raw),
        ("oof", summary),
        ("by_seed", perseed),
        ("paired", pairs),
        ("classes", bylabel),
    ]:
        table(root / (name + ".csv"), rows)


def pack(root, spec):
    done = completed(root, spec)
    target = root / "results.zip"
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:

        def put(path):
            if path.is_file() and not path.is_symlink():
                z.write(path, path.relative_to(root).as_posix())

        for name in (
            "plan.json",
            "status.json",
            "environment.json",
            "gpu.csv",
            "by_fold.csv",
            "oof.csv",
            "by_seed.csv",
            "paired.csv",
            "classes.csv",
        ):
            put(root / name)
        for cfg in spec["jobs"]:
            folder = root / "jobs" / cfg["name"]
            if cfg["name"] in done:
                for name in ("summary.json", "finished.json", "oof.npz"):
                    put(folder / name)
            else:
                put(folder / "history.json")
    tmp.replace(target)
    return target
