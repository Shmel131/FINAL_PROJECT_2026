"""One training job and its checkpoints. Use run.py to select jobs."""
import hashlib
import math
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

import core as c

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
DATA = WORK / "data"
MODELS = {
    False: (c.RUBERT, c.MODEL_REVISION),
    True: ("cointegrated/rubert-tiny2", "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def space(extra=0):
    free = shutil.disk_usage(WORK).free / 2**30
    if free < 10 + extra:
        raise OSError(f"Свободно {free:.1f} GiB. Нужны {10+extra} GiB с резервом. "
                      "Освободи место и повтори запуск.")
    return round(free, 2)


def fetch_models(tiny):
    model, rev = MODELS[tiny]
    folder = WORK / "models" / model.split("/")[-1]
    folder.mkdir(exist_ok=True, parents=True)
    for name, sha in c.load_json(HERE / "weights.json")[folder.name].items():
        target = folder / name
        if target.is_file() and digest(target) == sha:
            continue
        space(1)
        tmp = target.with_suffix(".part")
        print("Загрузка", model, name)
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/{model}/resolve/{rev}/{name}"
                with urllib.request.urlopen(url, timeout=300) as r, tmp.open("wb") as stream:
                    shutil.copyfileobj(r, stream, length=1024**2)
                if digest(tmp) != sha:
                    raise OSError(f"SHA256 mismatch: {name}")
                tmp.replace(target)
                break
            except OSError:
                tmp.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
    return folder


def save_state(obj, path):
    space(3)
    part = path.with_suffix(".part")
    try:
        torch.save(obj, part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def read_state(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def encoder(folder, device):
    return AutoModel.from_pretrained(folder, local_files_only=True,
                                     add_pooling_layer=False, attn_implementation="eager").to(device)


def load_model(cfg, folder, device, head_only=False):
    base = None if head_only else encoder(folder, device)
    width = 768 if head_only else base.config.hidden_size
    return c.GraphRE(base, width, "joint", depth=cfg["depth"]).to(device)


class Corpus:
    def __init__(self, device, root, smoke=False, test=False):
        self.device, self.root, self.smoke = device, root, smoke
        space(1)
        c.download_dataset(DATA, ("train", "dev"))
        if test:
            c.download_dataset(DATA, ("test",))
        self.splits = ("test",) if test else ("train", "dev")
        self.schema = c.make_schema(DATA / "annotation.conf", c.load_split(DATA, "train")[2])
        self.datasets = {}
        self.frozen, self.teacher = {}, {}

    def get(self, tiny):
        if tiny not in self.datasets:
            reference = self.get(False)[2] if tiny else {}
            folder = fetch_models(tiny)
            tok = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)
            if not tok.is_fast:
                raise RuntimeError("Fast tokenizer required")
            docs = {}
            for split in self.splits:
                limit = (4 if split == "train" else 2) if self.smoke else None
                docs[split] = c.prepare_documents(DATA, split, tok, self.schema, limit,
                                                  reference.get(split))
                if not tiny:
                    stats = c.dataset_stats(docs[split])
                    print(split, stats)
                    c.save_json(stats, self.root / f"{split}_stats.json")
            self.datasets[tiny] = folder, tok, docs
        return self.datasets[tiny]

    @torch.no_grad()
    def features(self):
        if not self.frozen:
            folder, tok, docs = self.get(False)
            base = encoder(folder, self.device).eval()
            for split, batch in docs.items():
                values = {}
                for doc in batch:
                    with c.amp(self.device):
                        x = c.GraphRE.encode_tokens(base, doc, self.device, tok.pad_token_id)
                        values[doc.doc_id] = c.GraphRE.pool_mentions(x, doc).half().cpu()
                self.frozen[split] = values
        return self.frozen

    @torch.no_grad()
    def targets(self):
        if not self.teacher:
            folder, tok, docs = self.get(False)
            saved = read_state(self.root / "joint_42" / "best.pt")
            model = load_model(saved["signature"]["config"], folder, self.device)
            model.load_state_dict(saved["model"])
            model.eval()
            print("Логиты учителя joint_42 для train")
            for doc in docs["train"]:
                if not len(doc.pairs):
                    continue
                with c.amp(self.device):
                    logits = model(doc, np.arange(len(doc.pairs)), None, self.device,
                                   tok.pad_token_id)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(doc.doc_id)
                self.teacher[doc.doc_id] = logits.float().cpu()
        return self.teacher


def objective(logits, targets, weights, mode, teacher=None):
    if mode == "unweighted":
        weights = None
    loss = F.cross_entropy(logits, targets, weight=weights, label_smoothing=0.04,
                           reduction="none")
    if mode == "focal":
        pt = logits.softmax(-1).gather(1, targets[:, None]).squeeze(1)
        loss = loss * (1 - pt).square()
    hard = loss.mean() if weights is None else loss.sum() / weights[targets].sum()
    if teacher is None:
        return hard
    temp = 2.0
    soft = F.kl_div(F.log_softmax(logits / temp, dim=-1),
                    F.softmax(teacher / temp, dim=-1), reduction="batchmean") * temp**2
    return 0.5 * (hard + soft)


def epoch_step(model, cfg, train, embeddings, teacher, tokenizer, device, optimizer,
               scaler, weights, seed, step):
    model.train()
    rng = np.random.default_rng(seed)
    c.seed_everything(seed)
    start = time.monotonic()
    order = rng.permutation(len(train))
    total, docs, skipped, before = 0.0, 0, 0, step
    optimizer.zero_grad(set_to_none=True)
    for offset in range(0, len(order), 4):
        group = order[offset:offset+4]
        active = False
        for i in group:
            doc = train[i]
            indices = c.train_indices(doc, rng)
            if not len(indices):
                continue
            targets = c.tensor(doc.pair_labels[indices], device)
            soft = teacher[doc.doc_id][indices].to(device) if cfg.get("kd") else None
            with c.amp(device):
                logits = model(doc, indices, embeddings.get(doc.doc_id), device, tokenizer.pad_token_id)
            loss = objective(logits.float(), targets, weights, cfg.get("loss"), soft)
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"Nonfinite loss: {doc.doc_id}")
            total += loss.item()
            docs += 1
            scaler.scale(loss / len(group)).backward()
            active = True
        if active:
            c.set_lr(optimizer, step)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
            old = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old:
                skipped += 1
            else:
                step += 1
            optimizer.zero_grad(set_to_none=True)
        if offset % 160 == 0:
            space()
            print(f"  train {offset+len(group)}/{len(train)} | loss {total/max(docs,1):.4f}")
    if step == before:
        raise FloatingPointError("No successful updates. Check gradients and AMP.")
    return total/docs, step, time.monotonic()-start, skipped


@torch.no_grad()
def benchmark(model, docs, tok, device):
    # Every model includes its encoder, including frozen G2. Prepared input only.
    model.eval()
    times = []
    def once(doc):
        with c.amp(device):
            logits = model(doc, np.arange(len(doc.pairs)), None, device, tok.pad_token_id)
            positive = logits[:, 1:].float().masked_fill(~c.tensor(doc.legal[:, 1:], device), -torch.inf)
            return (positive.max(-1).values - logits[:, 0]).cpu()
    docs = [d for d in docs if len(d.pairs)]
    for doc in docs[:5]:
        once(doc)
    for _ in range(3):
        for doc in docs:
            start = time.perf_counter()
            once(doc)
            times.append((time.perf_counter()-start)*1000)
    return dict(p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                params=sum(p.numel() for p in model.parameters()), calls=len(times))


def train_job(corpus, cfg, job):
    folder, tok, docs = corpus.get(cfg.get("tiny", False))
    device = corpus.device
    frozen = cfg.get("frozen", False)
    seed = cfg["seed"]
    path = corpus.root / job
    path.mkdir(exist_ok=True)
    best_path, resume = path / "best.pt", path / "resume.pt"
    epochs = 1 if corpus.smoke else (24 if frozen else 12)
    sig = signature(cfg, corpus)
    embeddings = corpus.features() if frozen else {}
    teacher = corpus.targets() if cfg.get("kd") else {}
    c.seed_everything(seed)
    model = load_model(cfg, folder, device, frozen)
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    groups = [{"params": head, "base_lr": 1e-3 if frozen else 4e-4}]
    if not frozen:
        groups.append({"params": model.encoder.parameters(), "base_lr": 2e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=device.type == "cuda")
    history, best, step = [], None, 0
    if resume.is_file():
        state = read_state(resume)
        if state["signature"] != sig:
            raise ValueError(f"Incompatible resume for {job}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, step = state["history"], state["step"]
        del state
        print("Восстановлено эпох", len(history))
    if best_path.is_file():
        saved = read_state(best_path)
        if saved["signature"] != sig:
            raise ValueError(f"Incompatible best for {job}")
        best = saved["best"]
        del saved
    elif history:
        raise FileNotFoundError(best_path)
    weights = c.loss_weights(docs["train"], device)
    for epoch in range(len(history)+1, epochs+1):
        if best and epoch - 1 - best["epoch"] >= (5 if frozen else 3):
            break
        space(3)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loss, step, seconds, skipped = epoch_step(
            model, cfg, docs["train"], embeddings.get("train", {}), teacher, tok, device,
            optimizer, scaler, weights, seed + epoch * 1009, step)
        scores = c.score_documents(model, docs["dev"], embeddings.get("dev", {}), tok, device)
        threshold, f1 = c.calibrate(docs["dev"], scores)
        row = dict(epoch=epoch, loss=loss, threshold=threshold, dev_macro_f1=f1,
                   train_seconds=seconds, skipped_steps=skipped, free_gib=space(),
                   peak_gib=torch.cuda.max_memory_allocated()/2**30 if device.type=="cuda" else None)
        history.append(row)
        print(f"{job} | epoch {epoch} | dev macro-F1 {f1:.5f} | {seconds:.1f} s | skipped {skipped}")
        if best is None or f1 > best["dev_macro_f1"] + 1e-8:
            best = row
            save_state(dict(signature=sig, model=model.state_dict(), best=best), best_path)
        save_state(dict(signature=sig, history=history, step=step, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scaler=scaler.state_dict()), resume)
        c.save_json(history, path/"history.json")
    del optimizer
    model.load_state_dict(read_state(best_path)["model"])
    scores = c.score_documents(model, docs["dev"], embeddings.get("dev", {}), tok, device)
    report = c.summarize_predictions(docs["dev"], scores, best["threshold"])
    if abs(report["macro_f1"] - best["dev_macro_f1"]) > 1e-6:
        raise RuntimeError("Best checkpoint does not reproduce dev score")
    c.save_json(report, path/"dev_metrics.json")
    c.save_json(c.per_document_counts(docs["dev"], scores, best["threshold"]).tolist(),
                path/"dev_counts.json")
    if frozen:
        model.encoder = encoder(folder, device)
    bench = benchmark(model, docs["dev"], tok, device)
    summary = dict(signature=sig, best=best, history=history, benchmark=bench,
                   sha256=digest(best_path), checkpoint_mib=best_path.stat().st_size/2**20)
    c.save_json(summary, path/"summary.json")
    resume.unlink(missing_ok=True)
    print(job, "готов", bench)


def signature(cfg, corpus):
    sig = dict(config=cfg, version=1, smoke=corpus.smoke, device=corpus.device.type,
               data=c.DATA_REVISION, model=MODELS[cfg.get("tiny", False)][1])
    if cfg.get("kd"):
        sig["teacher_sha256"] = c.load_json(corpus.root/"joint_42"/"summary.json")["sha256"]
    return sig
