"""Frozen comparisons. No test scores or fine-tuned weights inform the plan."""

from crossval.design import build, sha
from night.plan import ROOT, WORK

SEEDS = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
TEACHERS = SEEDS[:3]
BLOCKS = (1, 3, 7, 10)
ARMS = {
    "mix": ("off", TEACHERS, 1.0, 0.75),
    "gap_mix": ("gap", TEACHERS, 1.0, 0.75),
    "attention": ("attention", (42,), 2.0, 0.5),
    "attention_mix": ("attention", TEACHERS, 1.0, 0.75),
    "multi_mix": ("multi", TEACHERS, 1.0, 0.75),
    "heads_mix": ("heads", TEACHERS, 1.0, 0.75),
    "adaptive_mix": ("adaptive", TEACHERS, 1.0, 0.75),
    "gap_mix_a50": ("gap", TEACHERS, 1.0, 0.5),
    "attention_mix_t2": ("attention", TEACHERS, 2.0, 0.75),
    "attention_mix_a50": ("attention", TEACHERS, 1.0, 0.5),
}
PAIRS = [
    ("attention_mix", "gap_mix"),
    ("gap_mix", "mix"),
    ("attention_mix", "mix"),
    ("attention_mix", "attention"),
    ("multi_mix", "gap_mix"),
    ("heads_mix", "attention_mix"),
    ("adaptive_mix", "gap_mix"),
    ("adaptive_mix", "attention_mix"),
    ("gap_mix", "gap_mix_a50"),
    ("attention_mix_t2", "attention_mix"),
    ("attention_mix", "attention_mix_a50"),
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
                        retain=False,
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
    from .heldout import audit

    x["split"] = audit(smoke)
    modules = ["finish", "bridge"]
    sources = {
        str(p.relative_to(ROOT)): sha(p) for m in modules for p in sorted((ROOT / m).glob("*.py"))
    }
    x.update(
        version="finish-1",
        workers=2 if cpu else 3,
        cv_hours=48,
        refit=False,
        selection_rule="maximum mean pooled OOF Macro-F1 over matched completed blocks; exact ties follow ARMS order",
        refit_seeds=list(SEEDS[: 1 if smoke else 7]),
        baselines=["joint", "hard", "mix", "gap_mix"],
        jobs=jobs(x["folds"], smoke),
        blocks=[1] if smoke else list(BLOCKS),
        comparisons=[list(pair) for pair in PAIRS],
        module_hashes=sources,
        primary="attention_mix minus gap_mix, paired pooled OOF Macro-F1",
        secondary="disjoint Micro-F1, all classes and excluding ABBREVIATION, Macro-F1 excluding ABBREVIATION",
    )
    return x


def output(smoke, cpu):
    return WORK / ("finish_cpu" if cpu else "finish_smoke" if smoke else "finish")


def cache(root, fold, seed):
    return root / f"teacher_f{fold}_s{seed}.pt"


def dependency(cfg):
    return [f"f{cfg['fold']}_joint_s{s}" for s in cfg["teachers"]]
