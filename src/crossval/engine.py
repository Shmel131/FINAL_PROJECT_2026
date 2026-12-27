"""One independent worker. The only imported weights are the pretrained encoders."""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import core as c
import train as base
from night.plan import announce, read, save
from night.worker import Stream

from .design import sha


def prepare(fold):
    # Only training relations can extend the annotation schema.
    train = c.load_split(base.DATA, "train")
    dev = c.load_split(base.DATA, "dev")
    schema = c.make_schema(base.DATA / "annotation.conf", {d: train[2][d] for d in fold["train"]})
    datasets = {}
    for tiny in [False, True]:
        folder = base.WORK / "models" / base.MODELS[tiny][0].split("/")[-1]
        tok = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)
        if not tok.is_fast:
            raise RuntimeError("Fast tokenizer required")
        docs = {}
        for split in ("train", "dev", "holdout"):
            texts, entities, labels = dev if split == "dev" else train
            docs[split] = []
            for i, d in enumerate(fold[split]):
                text = (texts / (d + ".txt")).read_bytes().decode("utf-8")
                ref = datasets[False][2][split][i] if tiny else None
                docs[split].append(
                    c.build_document(d, text, entities[d], labels[d], tok, schema, ref)
                )
        datasets[tiny] = (folder, tok, docs)
    return datasets


def teacher_path(root, fold, seed):
    return root / f"f{fold}_teacher_{seed}.pt"


class FoldStream(Stream):
    def __init__(self, root, fold, rank, smoke, cpu):
        self.root, self.rank, self.smoke = root, rank, smoke
        self.device = torch.device("cpu" if cpu else "cuda:0")
        self.fold = fold
        self.cache = {}
        self.probe = None
        self.datasets = prepare(fold)
        self.weights = c.loss_weights(self.datasets[False][2]["train"], self.device)

    def select(self, cfg):
        self.folder, self.tok, docs = self.datasets[cfg["family"] != "joint"]
        self.docs = {k: docs[k] for k in ("train", "dev")}
        self.holdout = docs["holdout"]
        for seed in cfg["teachers"]:
            if seed not in self.cache:
                current = cfg["fold"]
                path = teacher_path(self.root, current, seed)
                meta = read(self.root / "jobs" / f"f{current}_joint_s{seed}" / "finished.json")
                if sha(path) != meta["logits_sha256"]:
                    raise ValueError(f"Teacher cache mismatch: {path}")
                stored = base.read_state(path)
                if (stored["fold"], stored["seed"], stored["ids"]) != (
                    current,
                    seed,
                    self.fold["train"],
                ):
                    raise ValueError("Teacher training set mismatch")
                self.cache[seed] = stored["values"]

    @torch.no_grad()
    def make_targets(self, model, cfg):
        values = {}
        for d in self.docs["train"]:
            if len(d.pairs):
                with c.amp(self.device):
                    out = model(
                        d, np.arange(len(d.pairs)), None, self.device, self.tok.pad_token_id
                    )
                if not torch.isfinite(out).all():
                    raise FloatingPointError(d.doc_id)
                values[d.doc_id] = out.float().cpu()
        path = teacher_path(self.root, cfg["fold"], cfg["seed"])
        base.save_state(
            dict(fold=cfg["fold"], seed=cfg["seed"], ids=self.fold["train"], values=values), path
        )
        return sha(path)

    @torch.no_grad()
    def finish(self, cfg, folder):
        s = read(folder / "summary.json")
        path = folder / "best.pt"
        if cfg != s["config"] or sha(path) != s["sha256"]:
            raise RuntimeError("Checkpoint mismatch: " + cfg["name"])
        saved = base.read_state(path)
        if saved["config"] != cfg or saved["best"] != s["best"]:
            raise ValueError("Best-epoch record changed")
        model = base.load_model(cfg, self.folder, self.device)
        model.load_state_dict(saved["model"])
        model.eval()
        del saved
        # The held-out labels never enter epoch selection, sampling, or loss weights.
        scores = c.score_documents(model, self.holdout, {}, self.tok, self.device)
        t = s["best"]["threshold"]
        counts = c.per_document_counts(self.holdout, scores, t)
        nested = c.per_document_counts(self.holdout, scores, t, "nested")
        zero = c.per_document_counts(self.holdout, scores, 0.0)
        tmp = folder / "oof.tmp"
        with tmp.open("wb") as stream:
            np.savez_compressed(
                stream, counts=counts, nested=nested, zero=zero, ids=np.array(self.fold["holdout"])
            )
        tmp.replace(folder / "oof.npz")
        details = dict(
            job=cfg["name"],
            oof_sha256=sha(folder / "oof.npz"),
            threshold=t,
            macro=c.summarize_counts(counts)["macro_f1"],
            micro=c.summarize_counts(counts)["micro_f1"],
        )
        if cfg["family"] == "joint":
            details["logits_sha256"] = self.make_targets(model, cfg)
        if cfg["bench"]:
            details["benchmark"] = base.benchmark(model, self.docs["dev"], self.tok, self.device)
        details["summary_sha256"] = sha(folder / "summary.json")
        save(folder / "finished.json", details)

    def process(self, cfg, deadline):
        folder = self.root / "jobs" / cfg["name"]
        self.select(cfg)
        if not (folder / "summary.json").exists() and self.run(cfg, deadline) == "paused":
            return False
        self.finish(cfg, folder)
        # Only remove temporary weights in this job, after publishing the counters.
        (folder / "resume.pt").unlink(missing_ok=True)
        if not cfg["retain"]:
            (folder / "best.pt").unlink(missing_ok=True)
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return True


def main():
    torch.set_num_threads(2)
    root = Path(sys.argv[1])
    rank = int(sys.argv[2])
    spec = read(root / "plan.json")
    batch = read(root / f"worker_{rank}.json")
    fold = spec["folds"][batch["fold"] - 1]
    jobs = {j["name"]: j for j in spec["jobs"]}
    stream = FoldStream(root, fold, rank, spec["smoke"], spec["cpu"])
    for name in batch["names"]:
        if (root / "STOP").exists() or time.monotonic() >= batch["deadline"]:
            break
        cfg = jobs[name]
        if cfg["fold"] != fold["fold"]:
            raise ValueError(name)
        announce(f"worker {rank} | start {name}")
        if not stream.process(cfg, batch["deadline"]):
            break
        announce(f"worker {rank} | done {name}")


if __name__ == "__main__":
    main()
