"""Evaluate the two fixed T=1, alpha=.75 variants on the nine remaining seeds."""

from statistics import mean, stdev

from .plan import OUT, plan, read, table

REPLICATION = (303, 404, 505, 606, 707, 808, 909, 1001, 1102)
MIX = "mix_t1_a75"
SINGLE = "kd42_t1_a75"
CONTROLS = ("mix", "kd42", "hard")


def confirm_plan():
    old = plan()
    jobs = {}
    # All replicas belong to the retained main group. They are not pruned by dev score.
    for seed in REPLICATION:
        for family in (MIX, SINGLE):
            name = f"{family}_s{seed}"
            jobs[name] = dict(old[f"{family}_s42"], name=name, seed=seed, group="main")
    return jobs


def controls(sources, old_root=OUT):
    old = read(old_root / "plan.json")
    status = read(old_root / "status.json")
    if (
        status["state"] != "complete"
        or status["completed"] != 144
        or old["cpu"]
        or old["smoke"]
        or old["sources"] != sources
        or old["jobs"] != plan()
    ):
        raise ValueError(
            "Для сравнения нужен исходный завершённый прогон work/night с теми же данными и учителями"
        )
    baseline = {}
    for seed in REPLICATION:
        for family in CONTROLS:
            name = f"{family}_s{seed}"
            s = read(old_root / "jobs" / name / "summary.json")
            if s["config"] != old["jobs"][name] or s["best"] not in s["history"]:
                raise ValueError(name)
            baseline[name] = s["best"]["f1"]
    return baseline


def compare(root, items, baseline):
    if set(items) != set(confirm_plan()):
        raise ValueError("Incomplete replication")
    values = baseline | {k: v["best"]["f1"] for k, v in items.items()}
    rows = [
        {"seed": s, **{f: values[f"{f}_s{s}"] for f in (MIX, SINGLE, *CONTROLS)}}
        for s in REPLICATION
    ]
    table(root / "matched.csv", rows)
    pairs = []
    for a, b in [
        (MIX, "mix"),
        (MIX, SINGLE),
        (SINGLE, "kd42"),
        (MIX, "kd42"),
        (MIX, "hard"),
    ]:
        diff = [100 * (row[a] - row[b]) for row in rows]
        pairs.append(
            {
                "model": a,
                "reference": b,
                "n": len(diff),
                "dev_mean": mean(row[a] for row in rows),
                "reference_mean": mean(row[b] for row in rows),
                "delta_pp": mean(diff),
                "sd_delta_pp": stdev(diff),
                "wins": sum(d > 0 for d in diff),
            }
        )
    table(root / "paired.csv", pairs)
    return pairs
