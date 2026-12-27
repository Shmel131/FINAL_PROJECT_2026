"""Frozen comparisons. Never import the test split or an earlier fine-tuned model."""

from crossval.design import build, sha
from night.plan import ROOT, WORK

SEEDS = (42, 101, 202, 303, 404, 505, 606)
TEACHERS = SEEDS[:3]
BLOCKS = (1, 3, 7)
# context, teacher seeds, temperature, weight of KL
ARMS = {
    "gap": ("gap", (42,), 2.0, 0.5),
    "base": ("off", (42,), 2.0, 0.5),
    "doc": ("doc", (42,), 2.0, 0.5),
    "gap_hard": ("gap", (), 2.0, 0.0),
    "attention": ("attention", (42,), 2.0, 0.5),
    "multi": ("multi", (42,), 2.0, 0.5),
    "gap_t1": ("gap", (42,), 1.0, 0.5),
    "gap_t1_a75": ("gap", (42,), 1.0, 0.75),
    "mix": ("off", TEACHERS, 1.0, 0.75),
    "gap_mix": ("gap", TEACHERS, 1.0, 0.75),
    "gap_mix_t2": ("gap", TEACHERS, 2.0, 0.5),
}
PAIRS = [
    ("gap_mix", "mix"),
    ("gap", "doc"),
    ("gap_mix", "gap"),
    ("gap", "base"),
    ("gap", "gap_hard"),
    ("attention", "gap"),
    ("multi", "gap"),
    ("gap_t1", "gap"),
    ("gap_t1_a75", "gap_t1"),
    ("gap_mix", "gap_t1_a75"),
    ("gap_mix_t2", "gap"),
    ("gap_mix", "gap_mix_t2"),
]


def jobs(folds, smoke):
    out = []
    begin = 0
    for block in (1,) if smoke else BLOCKS:
        for f in folds:
            fold = f["fold"]

            def add(family, seed, context, teachers, t, alpha, fold=fold, block=block):
                teacher = family == "joint"
                out.append(
                    dict(
                        name=f"f{fold}_{family}_s{seed}",
                        family=family,
                        seed=seed,
                        fold=fold,
                        block=block,
                        depth=3,
                        context=context,
                        teachers=list(teachers),
                        temperature=t,
                        alpha=alpha,
                        epochs=1 if smoke else (12 if teacher else 24),
                        patience=3 if teacher else 5,
                        bench=False,
                        retain=not teacher and fold == 1 and seed == 42 and not smoke,
                    )
                )

            if not begin:
                for s in TEACHERS:
                    add("joint", s, "off", (), 2.0, 0.0)
            for s in SEEDS[begin:block]:
                for family, arm in ARMS.items():
                    add(family, s, *arm)
        begin = block
    return out


def plan(smoke=False, cpu=False):
    x = build(smoke, cpu)
    modules = ["parallel", "bridge"]
    sources = {
        str(p.relative_to(ROOT)): sha(p) for m in modules for p in sorted((ROOT / m).glob("*.py"))
    }
    x.update(
        version="parallel-1",
        jobs=jobs(x["folds"], smoke),
        blocks=[1] if smoke else list(BLOCKS),
        comparisons=[list(pair) for pair in PAIRS],
        module_hashes=sources,
        primary="gap_mix minus mix, mean of paired OOF Macro-F1 across 7 student seeds",
        secondary="disjoint Micro-F1, all classes and excluding ABBREVIATION, Macro-F1 excluding ABBREVIATION",
    )
    return x


def output(smoke, cpu):
    return WORK / ("parallel_cpu" if cpu else "parallel_smoke" if smoke else "parallel")


def cache(root, fold, seed):
    return root / f"teacher_f{fold}_s{seed}.pt"


def dependency(cfg):
    return [f"f{cfg['fold']}_joint_s{s}" for s in cfg["teachers"]]


def choose_speed(rates):
    # Pick the least concurrency within 5% of the recorded maximum.
    peak = max(rates.values())
    return min(n for n, v in rates.items() if v >= peak * 0.95)


def safe_slots(free_mib):
    # The previous V100 run used up to 4488 MiB including the large teacher.
    if free_mib < 12288:
        raise RuntimeError("На GPU 0 нужно хотя бы 12 ГиБ свободной памяти")
    return 3 if free_mib >= 24576 else 2 if free_mib >= 18432 else 1
