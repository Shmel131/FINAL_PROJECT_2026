"""Small, shareable archive. No network or GPU required."""
import csv
import json
import os
import statistics
import zipfile
from pathlib import Path

WORK = Path(__file__).resolve().parent / "work"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        s = read(path)
        cfg = s["signature"]["config"]
        best = s["best"]
        rows.append(dict(model=cfg["name"], seed=cfg["seed"], depth=cfg["depth"],
                         dev_macro_f1=best["dev_macro_f1"], epoch=best["epoch"],
                         threshold=best["threshold"], **s["benchmark"],
                         checkpoint_mib=s["checkpoint_mib"],
                         train_seconds=sum(r["train_seconds"] for r in s["history"]),
                         max_train_gib=max(r["peak_gib"] or 0 for r in s["history"])))
    table(root/"comparison.csv", rows)
    stats = []
    for name in sorted(set(r["model"] for r in rows)):
        scores = [r["dev_macro_f1"] for r in rows if r["model"] == name]
        stats.append(dict(model=name, runs=len(scores), mean_dev_macro_f1=statistics.mean(scores),
                          sample_sd=statistics.stdev(scores) if len(scores)>1 else None))
    table(root/"means.csv", stats)
    return rows


def pack():
    tmp = WORK/f"results.{os.getpid()}.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("runs", "test", "smoke"):
            root = WORK/folder
            for pattern in ("*.json", "*.csv", "*/*.json", "*/*.tsv"):
                for file in sorted(root.glob(pattern)):
                    if file.is_file() and not file.is_symlink() and file.stat().st_size <= 8*1024**2:
                        z.write(file, file.relative_to(WORK))
        for name in ("status.json", "environment.json", "plan.json", "test_manifest.json"):
            file = WORK/name
            if file.is_file():
                z.write(file, name)
    tmp.replace(WORK/"results.zip")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    pack()
    print(WORK/"results.zip")
