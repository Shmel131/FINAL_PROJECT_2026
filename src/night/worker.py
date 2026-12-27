"""One process per independent Tiny training stream. Never loads the test split."""

import gc
import math
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

import core as c
import train as base

from .plan import TEACHERS, announce, save


def objective(logits, y, weights, cfg, teacher_logits):
    hard = base.objective(logits, y, weights, None)
    if not teacher_logits:
        return hard
    temp, alpha = cfg["temperature"], cfg["alpha"]
    # Average distributions after softmax, not the teacher logits.
    target = torch.stack([F.softmax(x.float() / temp, dim=-1) for x in teacher_logits]).mean(0)
    soft = F.kl_div(F.log_softmax(logits / temp, dim=-1), target, reduction="batchmean") * temp**2
    return (1 - alpha) * hard + alpha * soft


class Stream:
    def __init__(self, root, rank, device, smoke, sources):
        self.root, self.device, self.rank = root, device, rank
        self.smoke, self.sources = smoke, sources
        # Both workers read the same files, with independent stats and GPU state.
        scratch = root / f"worker{rank}"
        scratch.mkdir(exist_ok=True)
        self.corpus = base.Corpus(device, scratch, smoke=smoke)
        self.folder, self.tok, self.docs = self.corpus.get(True)
        self.weights = c.loss_weights(self.docs["train"], device)
        self.cache = {}
        self.probe = None

    @torch.no_grad()
    def prepare(self):
        folder, tok, docs = self.corpus.get(False)
        for name in TEACHERS:
            key = int(name.split("_")[1])
            path = self.root / f"teacher_{key}.pt"
            if not path.exists():
                if self.rank:
                    raise RuntimeError("Teacher cache must be prepared by worker 0")
                announce(f"{name}: логиты на train")
                saved = base.read_state(base.WORK / "runs" / name / "best.pt")
                model = base.load_model(saved["signature"]["config"], folder, self.device)
                model.load_state_dict(saved["model"])
                model.eval()
                values = {}
                for doc in docs["train"]:
                    if not len(doc.pairs):
                        continue
                    with c.amp(self.device):
                        pred = model(
                            doc,
                            np.arange(len(doc.pairs)),
                            None,
                            self.device,
                            tok.pad_token_id,
                        )
                    if not torch.isfinite(pred).all():
                        raise FloatingPointError(doc.doc_id)
                    values[doc.doc_id] = pred.float().cpu()
                del saved, model
                base.save_state({"sha": self.sources[name], "values": values}, path)
                del values
            data = base.read_state(path)
            if data["sha"] != self.sources[name]:
                raise RuntimeError("Teacher changed: " + name)
            for doc in self.docs["train"]:
                if len(doc.pairs) and data["values"][doc.doc_id].shape != (
                    len(doc.pairs),
                    len(c.RELATIONS),
                ):
                    raise ValueError(f"Pair mismatch {doc.doc_id}")
            self.cache[key] = data["values"]
        self.corpus.datasets.pop(False, None)
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def model(self, cfg):
        c.seed_everything(cfg["seed"])
        model = base.load_model(cfg, self.folder, self.device)
        head = [v for k, v in model.named_parameters() if not k.startswith("encoder.")]
        optimizer = torch.optim.AdamW(
            [
                dict(params=head, base_lr=4e-4),
                dict(params=model.encoder.parameters(), base_lr=2e-5),
            ],
            weight_decay=0.01,
            foreach=False,
        )
        scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=self.device.type == "cuda")
        return model, optimizer, scaler

    def epoch(self, state, cfg, epoch, step, limit=None):
        model, opt, scaler = state
        model.train()
        seed = cfg["seed"] + 1009 * epoch
        rng = np.random.default_rng(seed)
        c.seed_everything(seed)
        docs = self.docs["train"]
        order = rng.permutation(len(docs))[:limit]
        start = time.monotonic()
        n, total, skipped, first = 0, 0.0, 0, step
        opt.zero_grad(set_to_none=True)
        for offset in range(0, len(order), 4):
            group = order[offset : offset + 4]
            used = False
            for idx in group:
                doc = docs[idx]
                ids = c.train_indices(doc, rng)
                if not len(ids):
                    continue
                target = c.tensor(doc.pair_labels[ids], self.device)
                teachers = [self.cache[k][doc.doc_id][ids].to(self.device) for k in cfg["teachers"]]
                with c.amp(self.device):
                    logits = model(doc, ids, None, self.device, self.tok.pad_token_id)
                loss = objective(logits.float(), target, self.weights, cfg, teachers)
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError(doc.doc_id)
                scaler.scale(loss / len(group)).backward()
                total += value
                n += 1
                used = True
            if used:
                c.set_lr(opt, step)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
                )
                old = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < old:
                    skipped += 1
                else:
                    step += 1
                opt.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        if first == step:
            raise FloatingPointError("No optimizer updates")
        return step, dict(loss=total / n, skipped=skipped, seconds=time.monotonic() - start, docs=n)

    def pilot(self, cfg, limit, epoch):
        if self.probe is None:
            self.probe = self.model(cfg)
        _, stats = self.epoch(self.probe, cfg, epoch, 0, limit)
        return stats

    def run(self, cfg, deadline):
        self.probe = None
        path = self.root / "jobs" / cfg["name"]
        path.mkdir(parents=True, exist_ok=True)
        resume = path / "resume.pt"
        bestfile = path / "best.pt"
        state = self.model(cfg)
        model, opt, scaler = state
        history, best, step = [], None, 0
        if resume.exists():
            s = base.read_state(resume)
            if s["config"] != cfg:
                raise ValueError("Resume config mismatch")
            model.load_state_dict(s["model"])
            opt.load_state_dict(s["optimizer"])
            scaler.load_state_dict(s["scaler"])
            history, step = s["history"], s["step"]
            del s
        if bestfile.exists():
            s = base.read_state(bestfile)
            if s["config"] != cfg:
                raise ValueError("Best config mismatch")
            # The atomic best checkpoint may be newer than the last optimizer
            # snapshot. Replay missing epochs, preserving the best dev score.
            best = s["best"]
            del s
        elif history:
            raise FileNotFoundError(bestfile)
        limit = 1 if self.smoke else cfg["epochs"]
        for epoch in range(len(history) + 1, limit + 1):
            if best and epoch - 1 - best["epoch"] >= cfg["patience"]:
                break
            base.space(3)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            step, row = self.epoch(state, cfg, epoch, step)
            scores = c.score_documents(model, self.docs["dev"], {}, self.tok, self.device)
            threshold, f1 = c.calibrate(self.docs["dev"], scores)
            micro = c.summarize_counts(c.per_document_counts(self.docs["dev"], scores, threshold))[
                "micro_f1"
            ]
            row.update(
                epoch=epoch,
                threshold=threshold,
                f1=f1,
                micro=micro,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30
                if self.device.type == "cuda"
                else None,
            )
            history.append(row)
            announce(
                f"worker {self.rank} | {cfg['name']} | epoch {epoch} | dev {f1:.5f} | {row['seconds']:.1f}s"
            )
            improved = best is None or f1 > best["f1"] + 1e-8
            if improved:
                best = row
                base.save_state(dict(model=model.state_dict(), best=row, config=cfg), bestfile)
            save(path / "history.json", history)
            done = epoch == limit or epoch - best["epoch"] >= cfg["patience"]
            pause = time.monotonic() >= deadline or (self.root / "STOP").exists()
            if not done and (pause or epoch % 4 == 0):
                base.save_state(
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(),
                        config=cfg,
                        history=history,
                        step=step,
                    ),
                    resume,
                )
            if pause and not done:
                return "paused"
            if done:
                break
        saved = base.read_state(bestfile)
        model.load_state_dict(saved["model"])
        best = saved["best"]
        scores = c.score_documents(model, self.docs["dev"], {}, self.tok, self.device)
        counts = c.per_document_counts(self.docs["dev"], scores, best["threshold"])
        report = c.summarize_counts(counts)
        if abs(report["macro_f1"] - best["f1"]) > 1e-6:
            raise RuntimeError("Dev checkpoint mismatch")
        save(path / "counts.json", counts.tolist())
        save(path / "metrics.json", report)
        save(
            path / "summary.json",
            dict(
                config=cfg,
                history=history,
                best=best,
                sha256=base.digest(bestfile),
                params=sum(x.numel() for x in model.parameters()),
                worker=self.rank,
            ),
        )
        resume.unlink(missing_ok=True)
        return "done"

    def bench(self, cfg):
        self.probe = None
        folder = self.root / "jobs" / cfg["name"]
        saved = base.read_state(folder / "best.pt")
        model = base.load_model(cfg, self.folder, self.device)
        model.load_state_dict(saved["model"])
        return base.benchmark(model, self.docs["dev"], self.tok, self.device)


def worker(conn, rank, root, smoke, cpu, sources):
    try:
        torch.set_num_threads(2)
        device = torch.device("cpu" if cpu else "cuda:0")
        stream = Stream(root, rank, device, smoke, sources)
        stream.prepare()
        conn.send(("ready", rank))
        while True:
            msg = conn.recv()
            if msg[0] == "exit":
                break
            result = getattr(stream, msg[0])(*msg[1:])
            if msg[0] == "run":
                # Reclaim cyclic references between models in a long-lived process.
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            conn.send(("ok", result))
    except EOFError:
        return
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()
