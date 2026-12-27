"""Frozen offline test of the V100 students. Does not fit thresholds or update weights."""

import fcntl
import gc
import platform
import time
import zipfile
from pathlib import Path
from statistics import mean, stdev

import torch
from transformers import AutoTokenizer

import core as c
import train as base

from .confirm import MIX, REPLICATION, SINGLE, confirm_plan
from .main import check_gpu, gpu
from .plan import ROOT, SEEDS, WORK, announce, plan, read, save, table

SPEC = Path(__file__).with_name("final_manifest.json")
OUT = WORK / "final_eval"
EXTRAS = ("hard", "kd42", "mix", "kd42_d0", "mix_d0")
PAIRS = [
    (MIX, SINGLE),
    ("kd42", "hard"),
    ("mix", "hard"),
    ("mix", "kd42"),
    ("mix", "mix_d0"),
    ("kd42", "kd42_d0"),
]
TEST_FILES = {
    "rus-test-ent.tsv": "3305459713ca1bfb036ab8293d91a7e87d00d6afb2de40ff0ebdc75fae0b4c56",
    "rus-test-rel.tsv": "1f3ddb2119aad26c96584204ea86424adadfb1815d60095daf708d9d253d9c06",
}


def design(spec):
    jobs = {}
    original = plan()
    new = confirm_plan()
    for block, families, seeds, configs in [
        ("confirm", (MIX, SINGLE), REPLICATION, new),
        ("night", EXTRAS, SEEDS, original),
    ]:
        for seed in seeds:
            for family in families:
                name = f"{family}_s{seed}"
                entry = spec["entries"][name]
                if entry["source"] != block:
                    raise ValueError(name)
                jobs[name] = (configs[name], entry)
    if set(spec["entries"]) != set(jobs) or spec["primary"] != [MIX, SINGLE]:
        raise ValueError("Unexpected test design")
    return jobs


def check_file(path, digest):
    if not path.is_file() or base.digest(path) != digest:
        raise ValueError(f"Файл отсутствует или изменился: {path}")


def checkpoint(name, entry, work=WORK):
    return work / entry["source"] / "jobs" / name / "best.pt"


def verify(spec, jobs):
    sources = spec["sources"]
    for key in ("core.py", "train.py"):
        check_file(ROOT / key, sources[key])
    for src in ("confirm", "night"):
        cfg = read(WORK / src / "plan.json")
        if cfg["cpu"] or cfg["smoke"] or cfg["sources"] != sources:
            raise ValueError("Несовпадение источников " + src)
    for name, (_, entry) in jobs.items():
        check_file(checkpoint(name, entry), entry["sha256"])
    check_file(base.DATA / "annotation.conf", sources["schema"])
    for tag in ["ent", "rel"]:
        f = f"rus-train-{tag}.tsv"
        check_file(base.DATA / "train" / f, sources[f + "train"])
    for folder, files in read(ROOT / "weights.json").items():
        for f, digest in files.items():
            check_file(WORK / "models" / folder / f, digest)


def prepare():
    for f, digest in TEST_FILES.items():
        check_file(base.DATA / "test" / f, digest)
    schema = c.make_schema(base.DATA / "annotation.conf", c.load_split(base.DATA, "train")[2])
    docs = None
    for tiny in [False, True]:
        folder = WORK / "models" / base.MODELS[tiny][0].split("/")[-1]
        tok = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)
        if not tok.is_fast:
            raise ValueError("Fast tokenizer required")
        # Keep the same pair candidates as the teacher and the first evaluation.
        docs = c.prepare_documents(base.DATA, "test", tok, schema, reference=docs)
    if len(docs) != 154 or sum(len(d.gold) for d in docs) != 7052:
        raise ValueError("Не совпала версия тестовой выборки")
    return folder, tok, docs


@torch.no_grad()
def evaluate(path, cfg, entry, model_dir, tok, docs, device, dest):
    saved = base.read_state(path)
    if (
        saved["config"] != cfg
        or saved["best"]["threshold"] != entry["threshold"]
        or saved["best"]["f1"] != entry["dev_macro"]
    ):
        raise ValueError("Не совпадает конфигурация " + cfg["name"])
    threshold = entry["threshold"]
    model = base.load_model(cfg, model_dir, device)
    model.load_state_dict(saved["model"], strict=True)
    scores = c.score_documents(model, docs, {}, tok, device)
    dest.mkdir(exist_ok=True, parents=True)
    counts = c.per_document_counts(docs, scores, threshold)
    metrics = c.summarize_counts(counts)
    for sub in ("nested", "disjoint"):
        metrics[sub + "_micro_f1"] = c.summarize_counts(
            c.per_document_counts(docs, scores, threshold, sub)
        )["micro_f1"]
    save(dest / "counts.json", counts.tolist())
    c.dump_predictions(docs, scores, threshold, dest / "predictions.tsv")
    record = {
        "job": cfg["name"],
        "family": cfg["family"],
        "seed": cfg["seed"],
        "source": entry["source"],
        "threshold": threshold,
        "dev_macro": entry["dev_macro"],
        "sha256": entry["sha256"],
        "test_macro": metrics["macro_f1"],
        "test_micro": metrics["micro_f1"],
        "nested_micro": metrics["nested_micro_f1"],
        "disjoint_micro": metrics["disjoint_micro_f1"],
        "counts_sha": base.digest(dest / "counts.json"),
        "predictions_sha": base.digest(dest / "predictions.tsv"),
    }
    save(dest / "record.json", record)
    return record


def summarize(root, rows):
    families = {}
    for row in rows:
        group = families.setdefault(row["family"], {})
        if row["seed"] in group:
            raise ValueError("Duplicate seed")
        group[row["seed"]] = row["test_macro"]
    summary = []
    for family in (MIX, SINGLE, *EXTRAS):
        v = families[family]
        seeds = REPLICATION if family in (MIX, SINGLE) else SEEDS
        if set(v) != set(seeds):
            raise ValueError("Incomplete family " + family)
        summary.append(
            {
                "family": family,
                "seeds": len(v),
                "test_macro_mean": mean(v.values()),
                "sd": stdev(v.values()),
            }
        )
    comparisons = []
    for a, b in PAIRS:
        if families[a].keys() != families[b].keys():
            raise ValueError("Unpaired seeds")
        d = [100 * (x - families[b][seed]) for seed, x in families[a].items()]
        comparisons.append(
            {
                "family": a,
                "reference": b,
                "seeds": len(d),
                "delta_pp": mean(d),
                "wins": sum(x > 0 for x in d),
            }
        )
    table(root / "families.csv", summary)
    table(root / "paired.csv", comparisons)


def pack(root, rows):
    tmp = root / "results.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in (
            "manifest.json",
            "environment.json",
            "comparison.csv",
            "families.csv",
            "paired.csv",
            "status.json",
        ):
            z.write(root / f, f)
        for r in rows:
            for f in ("counts.json", "predictions.tsv", "record.json"):
                path = Path("jobs") / r["job"] / f
                z.write(root / path, path.as_posix())
    tmp.replace(root / "results.zip")


def run(root):
    base.space(1)
    check_gpu(gpu(), starting=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна")
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    spec = read(SPEC)
    jobs = design(spec)
    manifest = dict(spec, test_revision=c.TEST_REVISION, test_files=TEST_FILES)
    path = root / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Изменён манифест ранее начатой проверки")
    save(path, manifest)
    announce("Сверка SHA256 весов и исходных данных")
    verify(spec, jobs)
    save(
        root / "environment.json",
        {
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "python": platform.python_version(),
        },
    )
    folder, tok, docs = prepare()
    rows = []
    for i, (name, (cfg, entry)) in enumerate(jobs.items(), 1):
        check_gpu(gpu())
        dest = root / "jobs" / name
        if (dest / "record.json").is_file():
            row = read(dest / "record.json")
            if (
                row["job"] != name
                or row["sha256"] != entry["sha256"]
                or row["threshold"] != entry["threshold"]
            ):
                raise ValueError(name)
            check_file(dest / "counts.json", row["counts_sha"])
            check_file(dest / "predictions.tsv", row["predictions_sha"])
        else:
            row = evaluate(checkpoint(name, entry), cfg, entry, folder, tok, docs, device, dest)
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)
        table(root / "comparison.csv", rows)
        save(root / "status.json", {"state": "running", "completed": i, "total": len(jobs)})
        announce(f"Готово {i}/{len(jobs)} | {name}")
    summarize(root, rows)
    save(root / "status.json", {"state": "complete", "completed": len(rows), "total": len(jobs)})
    pack(root, rows)
    announce(f"complete | {len(rows)}/{len(jobs)} | {root / 'results.zip'}")


def main():
    with (WORK / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Уже запущена другая очередь") from None
        OUT.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        try:
            run(OUT)
        except Exception as e:
            save(OUT / "status.json", {"state": "error", "message": str(e)})
            raise
        announce(f"Проверка заняла {(time.monotonic() - start) / 60:.1f} мин")


if __name__ == "__main__":
    main()
