"""Fixed queue. Only training and development sets are available to workers."""

import csv
import json
import os
import statistics
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUT = WORK / "night"
SEEDS = (42, 101, 202)
TEACHERS = tuple(f"joint_{i}" for i in SEEDS)


def plan():
    jobs = {}

    def add(group, family, teachers, depth=3, temp=2, alpha=0.5, seeds=SEEDS):
        for seed in seeds:
            name = f"{family}_s{seed}"
            if name in jobs:
                raise ValueError(name)
            jobs[name] = dict(
                name=name,
                group=group,
                family=family,
                seed=seed,
                teachers=teachers,
                depth=depth,
                temperature=temp,
                alpha=alpha,
                epochs=24,
                patience=5,
            )

    def core(group, seeds):
        add(group, "hard", [], alpha=0, seeds=seeds)
        for t in SEEDS:
            add(group, f"kd{t}", [t], seeds=seeds)
        add(group, "mix", list(SEEDS), seeds=seeds)
        add(group, "kd42_d0", [42], depth=0, seeds=seeds)
        add(group, "mix_d0", list(SEEDS), depth=0, seeds=seeds)

    core("main", SEEDS)
    for d in [1, 2]:
        for name, teachers in [("kd42", [42]), ("mix", list(SEEDS))]:
            add("depth", f"{name}_d{d}", teachers, depth=d)
    for temp, alpha in [(1, 0.5), (4, 0.5), (2, 0.25), (2, 0.75)]:
        for name, teachers in [("kd42", [42]), ("mix", list(SEEDS))]:
            add("loss", f"{name}_t{temp}_a{int(alpha * 100)}", teachers, temp=temp, alpha=alpha)
    core("repeat", (303, 404, 505))
    for temp in (1, 4):
        for alpha in (0.25, 0.75):
            for name, teachers in [("kd42", [42]), ("mix", list(SEEDS))]:
                add(
                    "interaction",
                    f"{name}_t{temp}_a{int(alpha * 100)}",
                    teachers,
                    temp=temp,
                    alpha=alpha,
                )
    for seeds in [(606, 707, 808), (909, 1001, 1102)]:
        core("repeat", seeds)
    return jobs


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summaries(root):
    return {p.parent.name: read(p) for p in sorted((root / "jobs").glob("*/summary.json"))}


def keep(items):
    # Preserve the whole matched primary experiment and four exploratory models.
    main = {n for n, s in items.items() if s["config"]["group"] == "main"}
    extra = sorted(set(items) - main, key=lambda n: (-items[n]["best"]["f1"], n))
    return main.union(extra[:4])


def update(root):
    items = summaries(root)
    retained = keep(items)
    rows, groups = [], {}
    for name, item in items.items():
        cfg, best = item["config"], item["best"]
        folder = root / "jobs" / name
        path = folder / "best.pt"
        if name not in retained:
            path.unlink(missing_ok=True)
        elif not path.is_file():
            raise FileNotFoundError(path)
        (folder / "resume.pt").unlink(missing_ok=True)
        rows.append(
            dict(
                job=name,
                group=cfg["group"],
                family=cfg["family"],
                seed=cfg["seed"],
                depth=cfg["depth"],
                dev_macro_f1=best["f1"],
                dev_micro_f1=best["micro"],
                threshold=best["threshold"],
                best_epoch=best["epoch"],
                epochs=len(item["history"]),
                params=item["params"],
                retained=path.exists(),
                train_seconds=sum(r["seconds"] for r in item["history"]),
            )
        )
        groups.setdefault(cfg["family"], {})[cfg["seed"]] = best["f1"]
    table(root / "comparison.csv", rows)
    # Avoid comparing a partial group to a completed group. Later replications are separate.
    means = []
    for family, scores in sorted(groups.items()):
        for block in [SEEDS, (303, 404, 505), (606, 707, 808), (909, 1001, 1102)]:
            if all(i in scores for i in block):
                vec = [scores[i] for i in block]
                means.append(
                    dict(
                        family=family,
                        seeds="/".join(map(str, block)),
                        dev_macro_mean=statistics.mean(vec),
                        sd=statistics.stdev(vec),
                    )
                )
    table(root / "means.csv", means)
    return items


def pack(root):
    temp = root / f"results.{os.getpid()}.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in ["*.json", "*.csv", "jobs/*/*.json"]:
            for file in sorted(root.glob(pattern)):
                if not file.is_symlink() and file.is_file() and file.stat().st_size < 5 * 1024**2:
                    z.write(file, file.relative_to(root))
    temp.replace(root / "results.zip")


def announce(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)
