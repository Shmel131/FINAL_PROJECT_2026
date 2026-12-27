"""Parallel workers. Reuse the Bridge optimiser, evaluation and canonical pair order."""

import time

import numpy as np
import torch

import core as c
import train as base
from bridge.engine import cpu_copy, cross_sentence, distill, store_tensor
from crossval.design import sha
from night.plan import announce, read, save
from night.worker import objective

from .design import cache
from .model import make


def epoch(state, cfg, epoch_no, step, train, targets, pad, weights, device):
    model, opt, scaler = state
    model.train()
    seed = cfg["seed"] + 1009 * epoch_no
    rng = np.random.default_rng(seed)
    c.seed_everything(seed)
    order = rng.permutation(len(train))
    start = time.monotonic()
    n = skipped = 0
    total = 0.0
    first = step
    opt.zero_grad(set_to_none=True)
    for offset in range(0, len(order), 4):
        group = order[offset : offset + 4]
        active = False
        for idx in group:
            d = train[idx]
            ids = c.train_indices(d, rng)
            if not len(ids):
                continue
            labels = c.tensor(d.pair_labels[ids], device)
            teachers = [t[d.doc_id][ids].to(device) for t in targets]
            with c.amp(device):
                logits = model(d, ids, None, device, pad).float()
            loss = objective(logits, labels, weights, cfg, teachers)
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(d.doc_id)
            scaler.scale(loss / len(group)).backward()
            total += value
            n += 1
            active = True
        if active:
            c.set_lr(opt, step)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
            )
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                skipped += 1
            else:
                step += 1
            opt.zero_grad(set_to_none=True)
    if step == first:
        raise RuntimeError("Нет обновлений оптимизатора")
    return step, dict(
        epoch=epoch_no, seconds=time.monotonic() - start, loss=total / n, docs=n, skipped=skipped
    )


def initialise(cfg, folder, device):
    c.seed_everything(cfg["seed"])
    model = make(cfg, folder, device)
    head = [p for k, p in model.named_parameters() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [dict(params=head, base_lr=4e-4), dict(params=model.encoder.parameters(), base_lr=2e-5)],
        weight_decay=0.01,
        foreach=False,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=device.type == "cuda")
    return model, opt, scaler


def fit(cfg, data, teacher, path, device, stop):
    folder, tok, docs = data
    model, opt, scaler = initialise(cfg, folder, device)
    weights = c.loss_weights(docs["train"], device)
    step, history, best, best_weights = 0, [], None, None
    snapshot = path / "resume.pt"
    if snapshot.exists():
        saved = base.read_state(snapshot)
        if saved["config"] != cfg:
            raise ValueError("Неверный snapshot")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history, best, step = saved["history"], saved["best"], saved["step"]
        best_weights = saved["best_weights"]
        del saved
        announce(f"{cfg['name']} | возобновление после эпохи {len(history)}")
    for ep in range(len(history) + 1, cfg["epochs"] + 1):
        step, row = epoch(
            (model, opt, scaler),
            cfg,
            ep,
            step,
            docs["train"],
            teacher,
            tok.pad_token_id,
            weights,
            device,
        )
        scores = c.score_documents(model, docs["dev"], {}, tok, device)
        threshold, score = c.calibrate(docs["dev"], scores)
        row.update(f1=score, threshold=threshold)
        history.append(row)
        if best is None or score > best["f1"] + 1e-8:
            best = row
            best_weights = cpu_copy(model)
        save(path / "history.json", history)
        announce(
            f"{cfg['name']} | эпоха {ep} | dev {score:.5f} | {row['seconds']:.1f} с | "
            f"пропусков AMP {row['skipped']}"
        )
        if ep == cfg["epochs"] or ep - best["epoch"] >= cfg["patience"]:
            break
        pause = stop.exists()
        # A teacher takes a few minutes. Restart it instead of writing its multi-GB optimizer.
        if cfg["family"] != "joint" and (pause or ep % 4 == 0):
            store_tensor(
                snapshot,
                dict(
                    config=cfg,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(),
                    history=history,
                    best=best,
                    step=step,
                    best_weights=best_weights,
                ),
            )
        if pause:
            return None
    del opt, scaler
    model.load_state_dict(best_weights)
    model.eval()
    scores = c.score_documents(model, docs["dev"], {}, tok, device)
    check = c.summarize_counts(c.per_document_counts(docs["dev"], scores, best["threshold"]))
    if abs(check["macro_f1"] - best["f1"]) > 1e-6:
        raise ValueError("Контрольная оценка dev не совпала")
    return model, dict(
        config=cfg, history=history, best=best, params=sum(p.numel() for p in model.parameters())
    )


def run_job(cfg, datasets, root, device, rank):
    path = root / "jobs" / cfg["name"]
    path.mkdir(exist_ok=True, parents=True)
    is_student = cfg["family"] != "joint"
    data = datasets[is_student]
    _, tok, docs = data

    targets = []
    for seed in cfg["teachers"]:
        p = cache(root, cfg["fold"], seed)
        info = read(root / "jobs" / f"f{cfg['fold']}_joint_s{seed}" / "finished.json")
        if not p.is_file() or sha(p) != info["logits_sha256"]:
            raise ValueError(f"Повреждён кэш {p}")
        stored = base.read_state(p)
        if set(stored) != {d.doc_id for d in docs["train"] if len(d.pairs)}:
            raise ValueError("Неверная обучающая часть учителя")
        if any(stored[d.doc_id].shape != (len(d.pairs), 15) for d in docs["train"] if len(d.pairs)):
            raise ValueError("Нарушен порядок кандидатов")
        targets.append(stored)
    result = fit(
        cfg, data, targets, path, device, (root.parent if cfg.get("refit") else root) / "STOP"
    )
    if result is None:
        return False
    model, summary = result
    details = dict(job=cfg["name"], worker=rank)
    if not is_student:
        details["logits_sha256"] = distill(
            model, data, device, cache(root, cfg["fold"], cfg["seed"])
        )
    if cfg["retain"]:
        store_tensor(
            path / "best.pt", dict(config=cfg, model=cpu_copy(model), best=summary["best"])
        )
        summary["sha256"] = sha(path / "best.pt")
    # Only now can the held-out predictions be scored.
    held = docs["holdout"]
    scores = c.score_documents(model, held, {}, tok, device)
    threshold = summary["best"]["threshold"]
    if cfg.get("refit"):
        from .heldout import encode

        save(path / "predictions.json", encode(held, scores, threshold))
        save(path / "summary.json", summary)
        details.update(
            threshold=threshold,
            predictions_sha256=sha(path / "predictions.json"),
            summary_sha256=sha(path / "summary.json"),
        )
        save(path / "finished.json", details)
        (path / "resume.pt").unlink(missing_ok=True)
        return True
    counts = c.per_document_counts(held, scores, threshold)
    with (path / "oof.tmp").open("wb") as fp:
        np.savez_compressed(
            fp,
            counts=counts,
            ids=np.array([d.doc_id for d in held]),
            nested=c.per_document_counts(held, scores, threshold, "nested"),
            zero=c.per_document_counts(held, scores, 0.0),
            cross=cross_sentence(held, scores, threshold),
        )
    (path / "oof.tmp").replace(path / "oof.npz")
    save(path / "summary.json", summary)
    metrics = c.summarize_counts(counts)
    details.update(
        threshold=threshold,
        macro=metrics["macro_f1"],
        micro=metrics["micro_f1"],
        oof_sha256=sha(path / "oof.npz"),
        summary_sha256=sha(path / "summary.json"),
    )
    save(path / "finished.json", details)
    (path / "resume.pt").unlink(missing_ok=True)
    return True
