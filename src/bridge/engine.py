"""A single training stream with isolated, bounded checkpoints and fixed held-out scores."""
import re
import time
from bisect import bisect_right

import numpy as np
import torch

import core as c
import train as base
from crossval.engine import prepare
from crossval.design import sha
from night.plan import announce, read, save
from night.worker import objective
from .model import make, gap_bounds, rivals, rank_loss


def store_tensor(path, payload):
    temp = path.with_suffix(".writing")
    try:
        torch.save(payload, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def cpu_copy(model):
    return {k: t.detach().to('cpu', copy=True) for k, t in model.state_dict().items()}


def epoch(state, cfg, epoch_no, step, train, targets, pad, weights, device):
    model, opt, scaler = state
    model.train()
    seed = cfg["seed"] + 1009 * epoch_no
    rng = np.random.default_rng(seed)
    rank_rng = np.random.default_rng(seed + 17729)
    c.seed_everything(seed)
    order = rng.permutation(len(train))
    start = time.monotonic()
    n = skipped = n_rivals = 0
    total = 0.
    first = step
    opt.zero_grad(set_to_none=True)
    for offset in range(0, len(order), 4):
        group = order[offset:offset+4]
        active = False
        for idx in group:
            d = train[idx]
            ids = c.train_indices(d, rng)
            if not len(ids):
                continue
            labels = c.tensor(d.pair_labels[ids], device)
            teachers = [targets[d.doc_id][ids].to(device)] if cfg["teachers"] else []
            with c.amp(device):
                logits = model(d, ids, None, device, pad).float()
            loss = objective(logits, labels, weights, cfg, teachers)
            if cfg["rank_weight"]:
                matches = rivals(d, ids, targets[d.doc_id].numpy(), cfg["ranking"], rank_rng)
                n_rivals += len(matches)
                loss = loss + cfg["rank_weight"] * rank_loss(logits, matches)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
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
    if cfg["ranking"] != 'off' and not n_rivals and cfg["epochs"] > 1:
        raise RuntimeError("Нет сопоставимых отрицательных пар")
    return step, dict(epoch=epoch_no, seconds=time.monotonic()-start, loss=total/n, docs=n,
                      rank_pairs=n_rivals, skipped=skipped)


def fit(cfg, data, teacher, path, device, stop):
    folder, tok, docs = data
    c.seed_everything(cfg["seed"])
    model = make(cfg, folder, device)
    head = [p for k, p in model.named_parameters() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW([dict(params=head, base_lr=4e-4),
                             dict(params=model.encoder.parameters(), base_lr=2e-5)],
                            weight_decay=.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=device.type == 'cuda')
    weights = c.loss_weights(docs["train"], device)
    step, history, best, best_weights = 0, [], None, None
    snapshot = path / "resume.pt"
    if snapshot.exists():
        saved = base.read_state(snapshot)
        if saved['config'] != cfg:
            raise ValueError("Неверный snapshot")
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        history, best, step = saved['history'], saved['best'], saved['step']
        best_weights = saved['best_weights']
        del saved
        announce(f"{cfg['name']} | возобновление после эпохи {len(history)}")
    for ep in range(len(history)+1, cfg["epochs"]+1):
        step, row = epoch((model, opt, scaler), cfg, ep, step, docs["train"],
                          teacher, tok.pad_token_id, weights, device)
        scores = c.score_documents(model, docs["dev"], {}, tok, device)
        threshold, score = c.calibrate(docs["dev"], scores)
        row.update(f1=score, threshold=threshold)
        history.append(row)
        if best is None or score > best['f1'] + 1e-8:
            best = row
            best_weights = cpu_copy(model)
        save(path/'history.json', history)
        announce(f"{cfg['name']} | эпоха {ep} | dev {score:.5f} | {row['seconds']:.1f} с | "
                 f"пар для ранжирования {row['rank_pairs']} | пропусков AMP {row['skipped']}")
        if ep == cfg["epochs"] or ep - best["epoch"] >= cfg["patience"]:
            break
        pause = stop.exists()
        # A teacher takes a few minutes. Restart it instead of writing its multi-GB optimizer.
        if cfg['teachers'] and (pause or ep % 4 == 0):
            store_tensor(snapshot, dict(config=cfg, model=model.state_dict(),
                         optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                         history=history, best=best, step=step, best_weights=best_weights))
        if pause:
            return None
    del opt, scaler
    model.load_state_dict(best_weights)
    model.eval()
    scores = c.score_documents(model, docs["dev"], {}, tok, device)
    check = c.summarize_counts(c.per_document_counts(docs["dev"], scores, best['threshold']))
    if abs(check["macro_f1"]-best['f1']) > 1e-6:
        raise ValueError("Контрольная оценка dev не совпала")
    return model, dict(config=cfg, history=history, best=best, params=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def distill(model, dataset, device, path):
    _, tok, docs = dataset
    values = {}
    for d in docs["train"]:
        if not len(d.pairs):
            continue
        with c.amp(device):
            pred = model(d, np.arange(len(d.pairs)), None, device, tok.pad_token_id)
        if not torch.isfinite(pred).all():
            raise FloatingPointError(d.doc_id)
        values[d.doc_id] = pred.float().cpu()
    store_tensor(path, values)
    return sha(path)


def cross_sentence(docs, scores, threshold):
    """Count even missed gold relations outside the candidate set."""
    out = np.zeros((len(docs), 3, 14), dtype=np.int64)
    for i, (d, labels, margins) in enumerate(zip(docs, scores.labels, scores.margins)):
        raw = (base.DATA/'train'/'texts'/(d.doc_id+'.txt')).read_bytes().decode('utf-8')
        ends = [m.end() for m in re.finditer(r'(?:[.!?…](?=\s+[А-ЯA-ZЁ]))|\n+', raw)]
        def same(a, b):
            return bisect_right(ends, min(a.start, a.end)) == bisect_right(ends, min(b.start, b.end))
        for h, t, rel in d.gold:
            if not same(h,t):
                out[i,0,rel-1] += 1
        for j in np.flatnonzero(margins >= threshold):
            h,t = (d.mentions[k] for k in d.pairs[j])
            if not same(h,t):
                r = labels[j]
                out[i,1,r-1] += 1
                out[i,2,r-1] += (h,t,r) in d.gold
    return out


@torch.no_grad()
def pipeline_time(model, data, device, both_tokenizers, schema, smoke):
    """Marked text in RAM, both tokenizers, graph, inference, threshold-ready CPU margins."""
    _, entities, _ = c.load_split(base.DATA, 'dev')
    docs = data[2]['dev']
    texts = {d.doc_id:(base.DATA/'dev'/'texts'/(d.doc_id+'.txt')).read_bytes().decode('utf-8')
             for d in docs}
    tok0, tok1 = both_tokenizers
    def one(d):
        x = (d.doc_id, texts[d.doc_id], entities[d.doc_id], set())
        reference = c.build_document(*x, tok0, schema)
        obj = c.build_document(*x, tok1, schema, reference)
        if hasattr(model,'placebo'):
            obj.gaps = gap_bounds(obj)
        c.score_documents(model, [obj], {}, tok1, device)
    for d in docs[:5]:
        one(d)
    times = []
    for _ in range(1 if smoke else 2):
        for d in docs:
            start = time.perf_counter()
            one(d)
            times.append((time.perf_counter()-start)*1000)
    return dict(marked_p50_ms=float(np.median(times)), marked_p95_ms=float(np.percentile(times,95)),
                marked_calls=len(times))


def run_job(cfg, datasets, root, device, spec, schema):
    path = root/'jobs'/cfg['name']
    path.mkdir(exist_ok=True, parents=True)
    is_student = bool(cfg['teachers'])
    data = datasets[is_student]
    _, tok, docs = data
    cache = root / ("teacher_%d.pt" % cfg["fold"])
    teacher = None
    if is_student:
        info = read(root/'jobs'/f"f{cfg['fold']}_joint_s42"/'finished.json')
        if not cache.is_file() or sha(cache) != info['logits_sha256']:
            raise ValueError(f"Повреждён кэш учителя {cache}")
        teacher = base.read_state(cache)
        for d in docs['train']:
            if len(d.pairs) and teacher[d.doc_id].shape != (len(d.pairs), 15):
                raise ValueError("Нарушен порядок пар")
    result = fit(cfg, data, teacher, path, device, root/'STOP')
    if result is None:
        return False
    model, summary = result
    details = dict(job=cfg["name"])
    if not is_student:
        details["logits_sha256"] = distill(model, data, device, cache)
    if cfg["retain"]:
        store_tensor(path/'best.pt', dict(config=cfg, model=cpu_copy(model), best=summary['best']))
        summary['sha256'] = sha(path/'best.pt')
    if cfg["bench"]:
        details['benchmark'] = base.benchmark(model, docs['dev'], tok, device)
        if is_student:
            details['benchmark'].update(pipeline_time(
                model, data, device, [datasets[t][1] for t in (False,True)], schema, spec["smoke"]))
    # Only now can the held-out predictions be scored.
    held = docs["holdout"]
    scores = c.score_documents(model, held, {}, tok, device)
    threshold = summary['best']['threshold']
    counts = c.per_document_counts(held, scores, threshold)
    with (path/'oof.tmp').open('wb') as fp:
        np.savez_compressed(fp, counts=counts, ids=np.array([d.doc_id for d in held]),
                nested=c.per_document_counts(held, scores, threshold, 'nested'),
                zero=c.per_document_counts(held, scores, 0.0),
                cross=cross_sentence(held, scores, threshold))
    (path/'oof.tmp').replace(path/'oof.npz')
    save(path/'summary.json', summary)
    metrics = c.summarize_counts(counts)
    details.update(threshold=threshold, macro=metrics['macro_f1'], micro=metrics['micro_f1'],
                   oof_sha256=sha(path/'oof.npz'), summary_sha256=sha(path/'summary.json'))
    save(path/'finished.json', details)
    (path/'resume.pt').unlink(missing_ok=True)
    return True


def load_fold(fold, root):
    announce("Подготовка документов части " + str(fold["fold"]))
    datasets = prepare(fold)
    for ds in datasets[True][2].values():
        for d in ds:
            d.gaps = gap_bounds(d)
    labels = c.load_split(base.DATA, 'train')[2]
    schema = c.make_schema(base.DATA/'annotation.conf', {d: labels[d] for d in fold['train']})
    held = datasets[True][2]['holdout']
    save(root/f"coverage_{fold['fold']}.json", dict(
        **c.dataset_stats(held), gap_candidates=sum(int((d.gaps[:,1]>0).sum()) for d in held)))
    return datasets, schema
