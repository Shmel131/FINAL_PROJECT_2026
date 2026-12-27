"""Fixed experiment. Old code and input files are validated by crossval.design."""
from crossval.design import build, sha
from night.plan import ROOT, WORK, read, save

SEEDS = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
ARMS = {
    "base": ("off", "off"),
    "rank": ("off", "hard"),
    "gap": ("gap", "off"),
    "both": ("gap", "hard"),
    "doc_rank": ("doc", "hard"),
    "random_rank": ("off", "random"),
}
PAIRS = [
    ("both", "base"), ("rank", "base"), ("gap", "base"),
    ("both", "rank"), ("both", "gap"), ("both", "doc_rank"), ("rank", "random_rank"),
]
# After a complete block the partial report contains all five folds for the same seeds.
BLOCKS = (1, 3, 7, 10)


def jobs(folds, smoke):
    rows = []
    start = 0
    for stop in ((1,) if smoke else BLOCKS):
        for f in folds:
            fold = f["fold"]
            def add(family, seed, ctx, ranking):
                teacher = family == 'joint'
                rows.append(dict(
                    name=f"f{fold}_{family}_s{seed}", family=family, seed=seed, fold=fold,
                    block=stop, depth=3, context=ctx, ranking=ranking,
                    rank_weight=0.15 if ranking != 'off' else 0.0,
                    teachers=[] if teacher else [42], temperature=2.0,
                    alpha=0.0 if teacher else 0.5,
                    epochs=1 if smoke else (12 if teacher else 24),
                    patience=3 if teacher else 5, bench=seed == 42,
                    retain=not teacher and seed == 42 and fold == 1 and not smoke,
                ))
            if start == 0:
                add("joint", 42, "off", "off")
            for seed in SEEDS[start:stop]:
                for name, (ctx, ranking) in ARMS.items():
                    add(name, seed, ctx, ranking)
        start = stop
    return rows


def spec_for(smoke=False, cpu=False):
    plan = build(smoke, cpu)
    plan.update(version="bridge-1", jobs=jobs(plan["folds"], smoke),
                comparisons=[list(p) for p in PAIRS], primary="both - base, OOF Macro-F1",
                secondary="Micro-F1 on disjoint mentions", blocks=[1] if smoke else list(BLOCKS),
                bridge={p.name: sha(p) for p in sorted((ROOT / "bridge").glob("*.py"))})
    return plan


def freeze(root, spec):
    path = root / "plan.json"
    if path.exists():
        if read(path) != spec:
            raise RuntimeError("Изменился код, разбиения или план. Старые результаты оставлены на месте.")
    else:
        if (root / "jobs").exists():
            raise RuntimeError("Есть jobs без plan.json. Проверь каталог " + str(root))
        save(path, spec)


def output(smoke=False, cpu=False):
    return WORK / ("bridge_cpu" if cpu else "bridge_smoke" if smoke else "bridge")
