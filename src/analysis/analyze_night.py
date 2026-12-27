"""Recompute the Night study from the exported per-document counts, without CUDA."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from night.plan import ROOT, SEEDS, TEACHERS, plan, read, table

OUT = ROOT.parent / "results" / "night_144"
PAIRS = [
    ("mix", "hard"),
    ("kd42", "hard"),
    ("kd101", "hard"),
    ("kd202", "hard"),
    ("mix", "kd42"),
    ("mix", "mix_d0"),
    ("kd42", "kd42_d0"),
    ("mix_t1_a75", "mix"),
    ("mix_t1_a75", "kd42"),
    ("mix_t1_a75", "kd42_t1_a75"),
    ("mix_t1_a75", "hard"),
]


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def raw_gold(path, labels):
    with path.open(encoding="utf-8-sig") as stream:
        records = {
            tuple(
                row[k]
                for k in (
                    "document_id",
                    "head_span",
                    "head_type",
                    "tail_span",
                    "tail_type",
                    "relation",
                )
            )
            for row in csv.DictReader(stream, delimiter="\t")
        }
    lookup = {d: i for i, d in enumerate(sorted({r[0] for r in records}))}
    gold = np.zeros((len(lookup), len(labels)), dtype=int)
    for r in records:
        gold[lookup[r[0]], labels.index(r[-1])] += 1
    return gold


def analyze(z, dev=None):
    def data(f):
        return json.loads(z.read(f + ".json"))

    def rows(f):
        return list(csv.DictReader(io.StringIO(z.read(f + ".csv").decode("utf-8-sig"))))

    assert z.testzip() is None
    status, config = data("status"), data("plan")
    assert (
        status["state"] == "complete"
        and status["completed"] == status["planned"] == 144
    )
    assert not config["smoke"] and not config["cpu"] and config["jobs"] == plan()
    manifest = read(ROOT.parent / "results" / "v100" / "test_manifest.json")["entries"]
    for teacher in TEACHERS:
        assert config["sources"][teacher] == manifest[teacher]["sha256"]
    for f in ["core.py", "train.py"]:
        assert (
            hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == config["sources"][f]
        )
    if dev:
        assert (
            hashlib.sha256(dev.read_bytes()).hexdigest()
            == config["sources"]["rus-dev-rel.tsvdev"]
        )
    jobs = rows("comparison")
    assert len(jobs) == len({r["job"] for r in jobs}) == 144
    groups = defaultdict(dict)
    all_epochs = []
    gold = None
    for row in jobs:
        name = row["job"]
        folder = "jobs/" + name + "/"
        s, m, h = [data(folder + x) for x in ["summary", "metrics", "history"]]
        cfg = s["config"]
        assert (
            config["jobs"][name] == cfg
            and cfg["family"] == row["family"]
            and cfg["seed"] == int(row["seed"])
        )
        assert s["history"] == h and len(h) == int(row["epochs"])
        assert max(h, key=lambda ep: ep["f1"]) == s["best"]
        all_epochs.extend(h)
        doc = np.asarray(data(folder + "counts"))
        assert doc.shape == (50, 3, 14) and doc.min() >= 0
        assert (doc[:, 2] <= doc[:, :2].min(axis=1)).all()
        if gold is None:
            labels = list(m["per_relation"])
            gold = raw_gold(dev, labels) if dev else doc[:, 0]
        assert list(m["per_relation"]) == labels and np.array_equal(gold, doc[:, 0])
        g, p, t = doc.sum(axis=0)
        v = ratio(2 * t, g + p)
        macro = float(v.mean())
        micro = float(2 * t.sum() / (g + p).sum())
        np.testing.assert_allclose(
            v, [m["per_relation"][k]["f1"] for k in labels], rtol=0, atol=1e-12
        )
        for key, metric in [("macro", macro), ("micro", micro)]:
            scores = [
                float(row["dev_" + key + "_f1"]),
                m[key + "_f1"],
                s["best"]["f1" if key == "macro" else "micro"],
            ]
            np.testing.assert_allclose(scores, metric, rtol=0, atol=1e-12)
        groups[cfg["family"]][cfg["seed"]] = v
    summary, detail = [], []
    for family, run in groups.items():
        scores = np.stack(list(run.values()))
        macro = scores.mean(axis=1)
        summary.append(
            {
                "family": family,
                "seeds": len(run),
                "dev_macro_mean": macro.mean(),
                "sd": macro.std(ddof=1),
                "min": macro.min(),
                "max": macro.max(),
                "mean_42_101_202": np.mean([run[i] for i in SEEDS]),
            }
        )
        for i, k in enumerate(labels):
            detail.append(
                {
                    "family": family,
                    "relation": k,
                    "support": int(gold[:, i].sum()),
                    "seeds": len(run),
                    "dev_f1": scores[:, i].mean(),
                }
            )
    rng = np.random.default_rng(20261215)
    comparisons = []
    for a, b in PAIRS:
        seeds = sorted(groups[a].keys() & groups[b].keys())
        d = np.stack([groups[a][k] - groups[b][k] for k in seeds]) * 100
        delta = d.mean(1)
        lo = hi = ""
        if len(seeds) >= 12:
            # Resample paired training seeds, holding the dev corpus fixed.
            samples = rng.choice(delta, size=(50000, len(delta))).mean(axis=1)
            lo, hi = np.percentile(samples, [2.5, 97.5])
        comparisons.append(
            {
                "model": a,
                "reference": b,
                "n": len(seeds),
                "delta_pp": delta.mean(),
                "wins": int((delta > 0).sum()),
                "better_classes": int((d.mean(0) > 0).sum()),
                "seed_bootstrap_low_pp": lo,
                "seed_bootstrap_high_pp": hi,
            }
        )
    gpu = rows("gpu")
    telemetry = []
    for key in list(gpu[0])[1:]:
        v = np.array([float(row[key]) for row in gpu])
        telemetry.append(
            {
                "metric": key,
                "measurements": len(v),
                "mean": v.mean(),
                "min": v.min(),
                "median": np.median(v),
                "p95": np.percentile(v, 95),
                "max": v.max(),
                "last": v[-1],
            }
        )
    OUT.mkdir(exist_ok=True, parents=True)
    for f in ["comparison.csv", "pilot.json", "solo_latency.json", "status.json"]:
        (OUT / f).write_bytes(z.read(f))
    table(
        OUT / "families.csv",
        sorted(summary, key=lambda r: (-r["seeds"], -r["dev_macro_mean"])),
    )
    table(OUT / "paired.csv", comparisons)
    table(OUT / "telemetry.csv", telemetry)
    table(OUT / "by_class.csv", detail)
    print(
        "Validated",
        len(jobs),
        "jobs,",
        len(groups),
        "families,",
        len(all_epochs),
        "epochs,",
        sum(e["skipped"] for e in all_epochs),
        "skipped steps,",
        gold.sum(),
        "dev relations",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path, nargs="?", default=OUT / "BioNNE_Night.zip")
    p.add_argument("--dev", type=Path)
    args = p.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        analyze(archive, args.dev)
