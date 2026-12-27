"""OOF evaluation with matched resampling. Standard tables keep the previous CV format."""

import zipfile
from collections import defaultdict

import numpy as np
from crossval.report import aggregate, f1, micro
from night.plan import save, table

from .design import SEEDS


def score(arr, kind):
    return micro(arr) if kind == "micro" else f1(arr).mean(-1)


def paired(a, b, kind, bootstrap):
    if a.shape != b.shape or not np.array_equal(a[:, :, 0], b[:, :, 0]):
        raise ValueError("Incompatible targets")
    d = 100 * (score(a.sum(1), kind) - score(b.sum(1), kind))
    row = dict(
        delta_pp=float(d.mean()), wins=int((d > 0).sum()), seeds=len(d), doc_low="", doc_high=""
    )
    if bootstrap:
        if kind == "micro":
            a = a.sum(-1, keepdims=True)
            b = b.sum(-1, keepdims=True)
        n = a.shape[1]
        data = np.stack([a, b]).transpose(2, 0, 1, 3, 4).reshape(n, -1).astype(float)
        rng = np.random.default_rng(20261223)
        diffs = []
        for _ in range(20):
            w = rng.multinomial(n, np.full(n, 1 / n), size=250).astype(float)
            v = score((w @ data).reshape(250, 2, len(d), 3, -1), kind).mean(2)
            diffs.extend(100 * (v[:, 0] - v[:, 1]))
        row["doc_low"], row["doc_high"] = np.percentile(diffs, [2.5, 97.5])
    return row


def summarize(root, spec, block):
    import core

    if core.RELATIONS[1] != "ABBREVIATION":
        raise ValueError("Label order changed")
    part = dict(spec, jobs=[j for j in spec["jobs"] if j["block"] <= block])
    aggregate(root, part)
    frames = defaultdict(lambda: defaultdict(dict))
    for j in part["jobs"]:
        with np.load(root / "jobs" / j["name"] / "oof.npz", allow_pickle=False) as d:
            x = np.stack((d["counts"], d["counts"] - d["nested"], d["cross"]))
            if (
                np.any(x < 0)
                or np.any(x[:, :, 2] > x[:, :, 0])
                or np.any(x[:, :, 2] > x[:, :, 1])
                or np.any(x[2] > x[0])
            ):
                raise ValueError("Inconsistent counters")
            frames[j["family"]][j["seed"]][j["fold"]] = x
    raw = {}
    slices = []
    for name, by_seed in frames.items():
        if name != "joint" and sorted(by_seed) != list(SEEDS[:block]):
            raise ValueError("Missing seed for " + name)
        data = np.stack(
            [
                np.concatenate([by_seed[s][f["fold"]] for f in spec["folds"]], axis=1)
                for s in sorted(by_seed)
            ]
        )
        raw[name] = data
        for ix, subset in enumerate(("all", "disjoint", "cross_sentence")):
            for begin, label in ((0, "all"), (1, "no_abbreviation")):
                vals = data[:, ix, :, :, begin:].sum(1)
                g, p, t = vals.sum(-1).T
                slices.append(
                    dict(
                        family=name,
                        subset=subset,
                        labels=label,
                        seeds=len(g),
                        gold=int(g[0]),
                        macro_f1=float(score(vals, "macro").mean()),
                        micro_f1=float(micro(vals).mean()),
                        precision=float((t / np.maximum(1, p)).mean()),
                        recall=float((t / np.maximum(1, g)).mean()),
                    )
                )
    diffs = []
    for i, (a, b) in enumerate(part["comparisons"]):
        for name, ix, begin, kind in [
            ("macro_no_abbreviation", 0, 1, "macro"),
            ("disjoint_micro", 1, 0, "micro"),
            ("disjoint_micro_no_abbreviation", 1, 1, "micro"),
        ]:
            diffs.append(
                dict(
                    family=a,
                    reference=b,
                    metric=name,
                    **paired(
                        raw[a][:, ix, :, :, begin:],
                        raw[b][:, ix, :, :, begin:],
                        kind,
                        block > 1 and i < 3,
                    ),
                )
            )
    table(root / "slices.csv", slices)
    table(root / "slice_pairs.csv", diffs)
    save(
        root / "report.json",
        dict(
            complete_seeds=SEEDS[:block],
            n_jobs=len(part["jobs"]),
            smoke=spec["smoke"],
            final=block == spec["blocks"][-1],
            primary=spec["primary"],
            secondary=spec["secondary"],
            latency="solo_timing.csv, fold 1, student seed 42",
        ),
    )


def pack(root, spec):
    tmp = root / "results.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:

        def put(p):
            if p.is_file() and not p.is_symlink():
                z.write(p, p.relative_to(root).as_posix())

        for name in (
            "plan.json",
            "status.json",
            "report.json",
            "environment.json",
            "gpu.csv",
            "pilot.json",
            "events.csv",
            "memory_cap.json",
            "by_fold.csv",
            "oof.csv",
            "classes.csv",
            "paired.csv",
            "by_seed.csv",
            "slices.csv",
            "slice_pairs.csv",
            "solo_timing.csv",
        ):
            put(root / name)
        for fold in spec["folds"]:
            put(root / f"coverage_{fold['fold']}.json")
        for j in spec["jobs"]:
            p = root / "jobs" / j["name"]
            if (p / "finished.json").is_file():
                for name in ("summary.json", "finished.json", "oof.npz"):
                    put(p / name)
            else:
                put(p / "history.json")
    tmp.replace(root / "results.zip")
    return root / "results.zip"
