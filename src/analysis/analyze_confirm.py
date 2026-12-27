"""Verify dev exports and build the frozen evaluation list without test metrics."""

import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict

import numpy as np

from .analyze_night import OUT as NIGHT
from .analyze_night import ratio, raw_gold
from night.confirm import MIX, REPLICATION, SINGLE, confirm_plan
from night.plan import ROOT, SEEDS, plan, table

OUT = ROOT.parent / "results" / "confirmation"
BLOCKS = {
    "confirm": ((MIX, SINGLE), REPLICATION),
    "night": (("hard", "kd42", "mix", "kd42_d0", "mix_d0"), SEEDS),
}


def rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8-sig"))))


def data(z, name):
    return json.loads(z.read(name + ".json"))


def verify_job(z, row, cfg, reference):
    folder = "jobs/" + cfg["name"] + "/"
    s = data(z, folder + "summary")
    h = data(z, folder + "history")
    metrics = data(z, folder + "metrics")
    counts = np.asarray(data(z, folder + "counts"))
    assert counts.shape == (50, 3, 14) and np.all(counts >= 0)
    assert np.all(counts[:, 2:3] <= counts[:, :2])
    assert cfg == s["config"] and h == s["history"] and max(h, key=lambda x: x["f1"]) == s["best"]
    assert s["best"]["threshold"] == float(row["threshold"])
    assert len(h) == int(row["epochs"]) and int(row["seed"]) == cfg["seed"]
    names = list(metrics["per_relation"])
    if reference is not None:
        assert names == reference[0] and np.array_equal(counts[:, 0], reference[1])
    g, p, t = counts.sum(axis=0)
    f = ratio(2 * t, g + p)
    micro = 2 * t.sum() / (g + p).sum()
    np.testing.assert_allclose(
        [metrics["per_relation"][n]["f1"] for n in names], f, rtol=0, atol=1e-12
    )
    for key, value, field in [("macro", f.mean(), "f1"), ("micro", micro, "micro")]:
        np.testing.assert_allclose(
            [metrics[key + "_f1"], s["best"][field], float(row["dev_" + key + "_f1"])],
            value,
            rtol=0,
            atol=1e-12,
        )
    return s, f, (names, counts[:, 0])


def analyze(new, old, dev=None):
    src = data(new, "plan")["sources"]
    assert src == data(old, "plan")["sources"]
    scores = defaultdict(dict)
    reference = None
    entries = {}
    for z, block, expected in [(new, "confirm", confirm_plan()), (old, "night", plan())]:
        status = data(z, "status")
        cfg = data(z, "plan")
        assert z.testzip() is None and status["state"] == "complete"
        assert not cfg["smoke"] and not cfg["cpu"] and cfg["jobs"] == expected
        records = rows(z, "comparison")
        assert len(records) == len(expected) == status["completed"]
        assert {r["job"] for r in records} == set(expected)
        families, seeds = BLOCKS[block]
        for r in records:
            name = r["job"]
            job = expected[name]
            family, seed = job["family"], job["seed"]
            s, f, reference = verify_job(z, r, job, reference)
            assert seed not in scores[family]
            scores[family][seed] = f
            if family in families and seed in seeds:
                assert r["retained"] == "True"
                entries[name] = {
                    "source": block,
                    "sha256": s["sha256"],
                    "threshold": s["best"]["threshold"],
                    "dev_macro": s["best"]["f1"],
                }
    assert len(entries) == 33
    labels, gold = reference
    if dev:
        assert hashlib.sha256(dev.read_bytes()).hexdigest() == src["rus-dev-rel.tsvdev"]
        np.testing.assert_array_equal(raw_gold(dev, labels), gold)
    assert gold.sum() == 2521
    matched = rows(new, "matched")
    assert [int(r["seed"]) for r in matched] == list(REPLICATION)
    for r in matched:
        seed = int(r["seed"])
        for name, value in r.items():
            if name != "seed":
                assert abs(scores[name][seed].mean() - float(value)) < 1e-12
    overview, detail = [], []
    for name in [MIX, SINGLE, "mix", "kd42", "hard"]:
        values = []
        for seeds in (SEEDS, REPLICATION, SEEDS + REPLICATION):
            matrix = np.stack([scores[name][s] for s in seeds])
            values.append(matrix.mean(axis=1))
            if len(seeds) == 9:
                for label, support, v in zip(labels, gold.sum(axis=0), matrix.mean(axis=0)):
                    detail.append(
                        {"model": name, "class": label, "n_gold": support, "mean_f1_9": v}
                    )
        overview.append(
            {
                "family": name,
                "dev_selection_3": values[0].mean(),
                "dev_replication_9": values[1].mean(),
                "sd_9": values[1].std(ddof=1),
                "dev_pooled_12": values[2].mean(),
                "sd_12": values[2].std(ddof=1),
            }
        )
    indices = np.random.default_rng(20261215).integers(0, 9, size=(50000, 9))
    comparisons = []
    for row in rows(new, "paired"):
        a, b = row["model"], row["reference"]
        d = np.stack([scores[a][s] - scores[b][s] for s in REPLICATION]) * 100
        delta = d.mean(axis=1)
        assert abs(delta.mean() - float(row["delta_pp"])) < 1e-10
        assert (delta > 0).sum() == int(row["wins"])
        lo, hi = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        comparisons.append(
            {
                **row,
                "seed_bootstrap_95_low_pp": lo,
                "seed_bootstrap_95_high_pp": hi,
                "classes_improved": (d.mean(0) > 0).sum(),
            }
        )
    gpu = rows(new, "gpu")
    telemetry = []
    for k in list(gpu[0])[1:]:
        v = np.array([float(x[k]) for x in gpu])
        telemetry.append(
            {
                "metric": k,
                "n": len(v),
                "min": v.min(),
                "median": np.median(v),
                "mean": v.mean(),
                "max": v.max(),
                "last": v[-1],
            }
        )
    for file in ("comparison.csv", "matched.csv", "status.json", "pilot.json", "solo_latency.json"):
        (OUT / file).write_bytes(new.read(file))
    for name, records in [
        ("families", overview),
        ("paired", comparisons),
        ("telemetry", telemetry),
        ("classes", detail),
    ]:
        table(OUT / (name + ".csv"), records)
    manifest = {
        "protocol": "bionne-v100-final-v1",
        "primary": [MIX, SINGLE],
        "sources": src,
        "entries": entries,
    }
    (ROOT / "night" / "final_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print("Verified 18 + 144 dev runs, 33 fixed checkpoints")


if __name__ == "__main__":
    dev = ROOT / "work" / "data" / "dev" / "rus-dev-rel.tsv"
    with (
        zipfile.ZipFile(OUT / "BioNNE_Confirm.zip") as new,
        zipfile.ZipFile(NIGHT / "BioNNE_Night.zip") as old,
    ):
        analyze(new, old, dev if dev.is_file() else None)
