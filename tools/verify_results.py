"""Check the published tables against individual runs. Python 3.11+, standard library only."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "finish_546"
SEEDS = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(f"Несоответствие в данных — {label}")


def equal(a, b, label):
    check(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12),
          f"{label} ({a} и {b})")


def verify_block(folder, summary, runs, macro, micro, gold):
    table = read(folder + summary)
    scores = {row["family"]: row for row in table}
    check(len(scores) == len(table), summary)
    raw = defaultdict(dict)
    for r in read(folder + runs):
        fam, seed = r["family"], int(r["seed"])
        check(seed not in raw[fam], (fam, seed))
        if folder:
            check(int(r["params"]) == int(scores[fam]["params"]), fam)
            check(-4 <= float(r["threshold"]) <= 9, (fam, seed, "threshold"))
        else:
            check(int(r["n_docs"]) == 715, (fam, seed, "n_docs"))
        raw[fam][seed] = r
    check(scores.keys() == raw.keys(), summary)
    classes = defaultdict(dict)
    for r in read(folder + "classes.csv"):
        row = classes[r["family"]]
        check(r["relation"] not in row, r["relation"])
        row[r["relation"]] = r
    check(scores.keys() == classes.keys(), "classes")
    for fam, row in scores.items():
        n = 3 if fam == "joint" else (7 if folder else 10)
        check(sorted(raw[fam]) == list(SEEDS[:n]) and int(row["seeds"]) == n, fam)
        for metric in (macro, micro):
            v = [float(r[metric]) for r in raw[fam].values()]
            check(all(0 <= x <= 1 for x in v), (fam, metric))
            equal(mean(v), row[metric], (fam, metric))
            if metric == macro:
                equal(stdev(v), row["sd"], (fam, "SD"))
        labels = classes[fam]
        check(len(labels) == 14 and sum(int(r["support"]) for r in labels.values()) == gold, fam)
        equal(mean(float(r["f1"]) for r in labels.values()), row[macro], (fam, "classes"))
    for r in read(folder + "paired.csv"):
        a, b = raw[r["family"]], raw[r["reference"]]
        common = sorted(a.keys() & b.keys())
        if folder:
            check(list(map(int, r["matched_seeds"].split())) == common, "matched_seeds")
        key = micro if r.get("metric") == "micro" else macro
        changes = [100 * (float(a[s][key]) - float(b[s][key])) for s in common]
        equal(mean(changes), r["delta_pp"], (r["family"], r["reference"], key))
        check(len(common) == int(r["seeds"]) and sum(x > 0 for x in changes) == int(r["wins"]),
              (r["family"], r["reference"], "wins"))
    return scores, sum(map(len, raw.values()))


def main():
    for rel, expected in json.loads((ROOT / "src/crossval/inputs.json").read_text()).items():
        if not rel.startswith("work/"):
            check(hashlib.sha256((ROOT / "src" / rel).read_bytes()).hexdigest() == expected, rel)
    cv, n = verify_block("", "oof.csv", "by_seed.csv", "oof_macro", "oof_micro", 23707)
    check(len(cv) == 11 and n * 5 == 515, "CV")
    selected = max((f for f in cv if f != "joint"), key=lambda f: float(cv[f]["oof_macro"]))
    test, m = verify_block("final/", "test.csv", "per_seed.csv", "macro_f1", "micro_f1", 7052)
    check(m == 31 and set(test) == {"hard", "joint", "mix", "gap_mix", selected}, "refit")
    check([k for k, v in test.items() if v["selected_by_cv"] == "True"] == [selected], "winner")
    times = read("final/solo_timing.csv")
    check(len(times) == len(test) and {r["family"] for r in times} == set(test), "timing")
    for r in times:
        f = r["family"]
        check(r["job"] == f"f1_{f}_s42" and int(r["calls"]) == 150, f)
        check(r["params"] == test[f]["params"] and 0 < float(r["p50_ms"]) <= float(r["p95_ms"]), f)
    print(f"CV: {5*n} обучений, выбор по OOF Macro-F1 — {selected} ({float(cv[selected]['oof_macro']):.5f})")
    print(f"Test: {m} запусков, совпали средние, SD, Macro-F1 по классам и парные разницы.")
    print("Модель         Macro-F1   Micro-F1   p50, мс   p95, мс")
    for r in times:
        f = r["family"]
        print(f"{f:13} {float(test[f]['macro_f1']):8.4f}   {float(test[f]['micro_f1']):8.4f}"
              f"   {float(r['p50_ms']):7.2f}   {float(r['p95_ms']):7.2f}")


if __name__ == "__main__":
    main()
