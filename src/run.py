"""Single GPU, one queue. No access to test during training."""
import argparse
import datetime
import fcntl
import gc
import json
import os
import platform
import sys
import traceback

import numpy as np
import torch
import transformers

import core as c
from train import (HERE, WORK, Corpus, digest, encoder, load_model, read_state,
                   signature, space, train_job)
import report


def plan(through=5):
    jobs = {}
    for path in sorted((HERE/"experiments").glob("*.json")):
        stage = int(path.name[:2])
        if stage > through:
            continue
        for row in c.load_json(path):
            seeds = row.pop("seeds")
            for seed in seeds:
                job = row["name"] + "_" + str(seed)
                if job in jobs:
                    raise ValueError(f"Duplicate job {job}")
                jobs[job] = dict(row, seed=seed, stage=stage)
    return jobs


def status(state, **info):
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    value = dict(state=state, utc=stamp, **info)
    print(json.dumps(value, ensure_ascii=False))
    c.save_json(value, WORK/"status.json")


def device_check(cpu=False):
    if cpu:
        device = torch.device("cpu")
        info = dict(device="CPU smoke only")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна. Проверь nvidia-smi и установку .venv.")
        device = torch.device("cuda")
        cap = torch.cuda.get_device_capability()
        arches = torch.cuda.get_arch_list()
        if cap == (7, 0) and "sm_70" not in arches:
            raise RuntimeError(f"В PyTorch нет sm_70 для V100: {arches}. Повтори bash setup.sh")
        free, total = torch.cuda.mem_get_info()
        info = dict(device=torch.cuda.get_device_name(), capability=cap, arches=arches,
                    vram_gib=total/2**30, free_vram_gib=free/2**30)
        print(info)
        x = torch.randn(256, 256, device=device, requires_grad=True)
        with c.amp(device):
            y = x @ x
        assert y.dtype == torch.float16
        y.float().mean().backward()
        torch.cuda.synchronize()
        if not torch.isfinite(x.grad).all():
            raise FloatingPointError("CUDA preflight")
        if free < 12*2**30:
            raise RuntimeError("Доступно меньше 12 GiB VRAM. Проверь nvidia-smi и ollama ps.")
    info.update(torch=str(torch.__version__), cuda=torch.version.cuda, python=platform.python_version(),
                transformers=transformers.__version__, numpy=np.__version__, free_disk_gib=space())
    c.save_json(info, WORK/"environment.json")
    return device


def training(device, jobs, smoke):
    root = WORK/("smoke" if smoke else "runs")
    root.mkdir(exist_ok=True)
    if smoke:
        jobs = {k:v for k,v in jobs.items() if k in ("joint_42", "tiny_kd_42")}
    else:
        c.save_json(plan(), WORK/"plan.json")
    corpus = Corpus(device, root, smoke=smoke)
    for i, (name, cfg) in enumerate(jobs.items(), 1):
        path = root/name
        status("smoke" if smoke else "training", job=name, number=i, total=len(jobs))
        if (path/"summary.json").exists():
            summary = c.load_json(path/"summary.json")
            if summary["signature"] != signature(cfg, corpus) or digest(path/"best.pt") != summary["sha256"]:
                raise RuntimeError(f"Изменилась конфигурация или веса {name}")
            (path/"resume.pt").unlink(missing_ok=True)
            print("Уже готово", name)
        else:
            train_job(corpus, cfg, name)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report.summarize(root)
        report.pack()
    status("smoke_complete" if smoke else "complete", completed=len(jobs))


def freeze_selection():
    root = WORK/"runs"
    jobs = plan()
    entries = {}
    for name, cfg in jobs.items():
        path = root/name
        if not (path/"summary.json").exists():
            raise RuntimeError(f"Очередь не завершена: {name}")
        summary = c.load_json(path/"summary.json")
        if summary["signature"]["config"] != cfg or digest(path/"best.pt") != summary["sha256"]:
            raise ValueError(name)
        entries[name] = dict(config=cfg, threshold=summary["best"]["threshold"],
                             dev=summary["best"]["dev_macro_f1"], sha256=summary["sha256"])
    selected = [k for k in jobs if jobs[k]["stage"] in (1, 3, 4)]
    for stage in (2, 5):
        choices = [k for k in jobs if jobs[k]["stage"] == stage]
        selected.append(max(choices, key=lambda k: entries[k]["dev"]))
    manifest = dict(primary="joint_42", test_revision=c.TEST_REVISION,
                    entries={k: entries[k] for k in selected})
    path = WORK/"test_manifest.json"
    if path.exists() and c.load_json(path) != manifest:
        raise RuntimeError("Test manifest already frozen and different")
    if not path.exists():
        c.save_json(manifest, path)
    return manifest


@torch.no_grad()
def evaluate(device):
    manifest = freeze_selection()
    root = WORK/"test"
    root.mkdir(exist_ok=True)
    corpus = Corpus(device, root, test=True)
    rows = []
    for name, entry in manifest["entries"].items():
        status("test", job=name)
        out = root/name
        out.mkdir(exist_ok=True)
        metrics = out/"metrics.json"
        if not metrics.exists():
            cfg = entry["config"]
            folder, tok, splits = corpus.get(cfg.get("tiny", False))
            docs = splits["test"]
            frozen = cfg.get("frozen", False)
            model = load_model(cfg, folder, device, head_only=frozen)
            model.load_state_dict(read_state(WORK/"runs"/name/"best.pt")["model"])
            if frozen:
                model.encoder = encoder(folder, device)
            scores = c.score_documents(model, docs, {}, tok, device)
            threshold = entry["threshold"]
            counts = c.per_document_counts(docs, scores, threshold)
            c.save_json(counts.tolist(), out/"counts.json")
            c.dump_predictions(docs, scores, threshold, out/"predictions.tsv")
            c.save_json(c.summarize_predictions(docs, scores, threshold), metrics)
            del model
        m = c.load_json(metrics)
        rows.append(dict(job=name, dev=entry["dev"], test_macro=m["macro_f1"],
                         test_micro=m["micro_f1"], low=m["macro_ci95"][0], high=m["macro_ci95"][1]))
        report.table(root/"comparison.csv", rows)
        report.pack()
    status("test_complete", completed=len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "smoke", "train", "test", "plan"])
    parser.add_argument("--through", type=int, choices=range(1,6), default=5)
    parser.add_argument("--cpu", action="store_true", help="Only for offline CPU smoke testing")
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(plan(args.through), indent=2))
        return
    if args.cpu and args.action != "smoke":
        parser.error("--cpu requires smoke")
    WORK.mkdir(exist_ok=True)
    lock = (WORK/"queue.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Очередь уже запущена.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        device = device_check(args.cpu)
        if args.action == "check":
            print("Проверка CUDA пройдена")
            return
        if args.action == "test":
            evaluate(device)
        else:
            training(device, plan(5 if args.action=="smoke" else args.through), args.action=="smoke")
    except (Exception, KeyboardInterrupt) as exc:
        previous = c.load_json(WORK/"status.json") if (WORK/"status.json").exists() else {}
        status("stopped", job=previous.get("job"), error=type(exc).__name__, detail=str(exc)[:500])
        traceback.print_exc()
        sys.exit(1)
    finally:
        report.pack()


if __name__ == "__main__":
    main()
