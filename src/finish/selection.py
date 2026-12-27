"""Choose by CV, persist the choice before refitting. This module never reads test data."""

import csv
import math

from crossval.design import sha
from night.plan import read, save

from .design import ARMS, SEEDS, TEACHERS


def lock(path, obj):
    if path.exists():
        if read(path) != obj:
            raise RuntimeError(f"Изменился зафиксированный протокол {path}")
    else:
        save(path, obj)
    return obj


def choose(root, spec):
    report = read(root / "report.json")
    block = len(report["complete_seeds"])
    if block not in spec["blocks"] or list(SEEDS[:block]) != report["complete_seeds"]:
        raise ValueError("Неполный блок CV")
    with (root / "oof.csv").open(encoding="utf-8-sig") as f:
        rows = {r["family"]: r for r in csv.DictReader(f)}
    scores = {family: float(rows[family]["oof_macro"]) for family in ARMS}
    if any(int(rows[k]["seeds"]) != block or not math.isfinite(v) for k, v in scores.items()):
        raise ValueError("Кандидаты проверены на разном числе повторов")
    winner = max(scores, key=scores.get)
    return lock(
        root / "selection.json",
        dict(
            selected=winner,
            rule=spec["selection_rule"],
            plan_sha256=sha(root / "plan.json"),
            cv_sha256=sha(root / "oof.csv"),
            oof=scores,
            complete_seeds=report["complete_seeds"],
            cv_jobs_used=report["n_jobs"],
            refit_seeds=spec["refit_seeds"],
            smoke=spec["smoke"],
            families=list(dict.fromkeys([*spec["baselines"], winner])),
        ),
    )


def refit_plan(spec, choice):
    smoke = spec["smoke"]
    tr = (
        spec["folds"][0]["train"]
        if smoke
        else sorted(d for f in spec["folds"] for d in f["holdout"])
    )
    dev = spec["folds"][0]["dev"]
    if set(tr) & set(dev) or len(tr) != len(set(tr)) or (not smoke and len(tr) != 715):
        raise ValueError("Некорректное разбиение для финала")
    tasks = []
    for family in choice["families"]:
        teacher = family == "joint"
        ctx, teachers, temp, alpha = ARMS.get(family, ("off", (), 2.0, 0.0))
        for seed in TEACHERS if teacher else spec["refit_seeds"]:
            tasks.append(
                dict(
                    name=f"f1_{family}_s{seed}",
                    family=family,
                    seed=seed,
                    fold=1,
                    block=1,
                    refit=True,
                    depth=3,
                    context=ctx,
                    teachers=list(teachers),
                    temperature=temp,
                    alpha=alpha,
                    epochs=1 if smoke else (12 if teacher else 24),
                    patience=3 if teacher else 5,
                    bench=False,
                    retain=seed == 42 and not smoke,
                )
            )
    return dict(
        version="refit-1",
        refit=True,
        cpu=spec["cpu"],
        smoke=smoke,
        workers=spec["workers"],
        blocks=[1],
        jobs=tasks,
        selection=choice,
        split=spec["split"],
        folds=[dict(fold=1, train=tr, dev=dev, holdout=[])],
    )
