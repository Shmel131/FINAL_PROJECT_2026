"""The relation table is only parsed by evaluate(), after every prediction is sealed."""

import hashlib
from collections import defaultdict

import numpy as np

from crossval.design import documents, fingerprint, sha
from night.plan import WORK, read, save, table

from .selection import lock

ENT = "3305459713ca1bfb036ab8293d91a7e87d00d6afb2de40ff0ebdc75fae0b4c56"
REL = "1f3ddb2119aad26c96584204ea86424adadfb1815d60095daf708d9d253d9c06"
TEXT = "9edd94f6d2ffe0aafaa7d833231e7ad330485b12080de7a4d58d864d26a3232c"


def audit(smoke):
    if smoke:
        return dict(name="dev_proxy", folder="data")
    folder = "data"
    if not (WORK / folder / "test" / "rus-test-rel.tsv").is_file():
        folder = "evaluation"
        # The test-only cache has no annotation.conf. Reuse it across check,
        # training and scoring, and verify the hashes below on every access.
        if not (WORK / folder / "test" / ".complete").is_file():
            import core as c

            c.download_dataset(WORK / folder, ("test",))
    path = WORK / folder / "test"
    if sha(path / "rus-test-ent.tsv") != ENT or sha(path / "rus-test-rel.tsv") != REL:
        raise ValueError("Изменились контрольные суммы test")
    test = documents(WORK / folder, "test")
    digest = hashlib.sha256(
        "".join(
            k + hashlib.sha256(t.encode()).hexdigest() for k, t in sorted(test.items())
        ).encode()
    ).hexdigest()
    if len(test) != 154 or digest != TEXT:
        raise ValueError("Не совпадают тексты test")
    hashes = {fingerprint(t) for t in test.values()}
    for split in ("train", "dev"):
        other = documents(WORK / "data", split)
        if set(test) & set(other) or hashes.intersection(map(fingerprint, other.values())):
            raise ValueError("Пересечение " + split + " и test")
    return dict(
        name="test",
        folder=folder,
        items=len(test),
        text_sha256=TEXT,
        entities_sha256=ENT,
        relations_sha256=REL,
        previous_test_access=True,
        overlap_train_dev_with_test=0,
    )


def prepare_blind(spec):
    import core as c
    from bridge.model import gap_bounds
    from crossval.engine import prepare

    fold = spec["folds"][0]
    data = prepare(fold)
    gold = c.load_split(WORK / "data", "train")[2]
    schema = c.make_schema(WORK / "data" / "annotation.conf", {i: gold[i] for i in fold["train"]})
    split = "dev" if spec["smoke"] else "test"
    path = WORK / spec["split"]["folder"] / split
    entities = defaultdict(dict)
    for r in c.read_tsv(path / f"rus-{split}-ent.tsv"):
        m = c.parse_mention(r["entity_span"], r["entity_type"])
        entities[r["document_id"]].setdefault(m, r["entity_text"])
    for d in fold["dev"] if spec["smoke"] else sorted(entities):
        text = (path / "texts" / (d + ".txt")).read_bytes().decode()
        ref = None
        for tiny in (False, True):
            _, tok, docs = data[tiny]
            ref = c.build_document(d, text, entities[d], set(), tok, schema, ref)
            docs["holdout"].append(ref)
    for items in data[True][2].values():
        for d in items:
            d.gaps = gap_bounds(d)
    return data, schema


def encode(docs, scores, threshold):
    out = {}
    for d, labels, margins in zip(docs, scores.labels, scores.margins, strict=True):
        if d.gold or len(margins) != len(d.pairs) or len(labels) != len(margins):
            raise ValueError("Blind prediction failed")
        records = []
        for j in np.flatnonzero(margins >= threshold):
            a, b = [d.mentions[k] for k in d.pairs[j]]
            records.append([a.start, a.end, a.kind, b.start, b.end, b.kind, int(labels[j])])
        out[d.doc_id] = records
    return out


def finished(root, spec):
    done = {}
    for j in spec["jobs"]:
        p = root / "jobs" / j["name"]
        if not (p / "finished.json").exists():
            continue
        info = read(p / "finished.json")
        s = read(p / "summary.json")
        if (
            info["job"] != j["name"]
            or s["config"] != j
            or info["threshold"] != s["best"]["threshold"]
            or info["summary_sha256"] != sha(p / "summary.json")
            or info["predictions_sha256"] != sha(p / "predictions.json")
            or (j["retain"] and s["sha256"] != sha(p / "best.pt"))
        ):
            raise ValueError("Изменился результат " + j["name"])
        done[j["name"]] = info["predictions_sha256"]
    return done


def counters(ids, record, gold):
    import core as c

    if set(ids) != set(record):
        raise ValueError("Неполное покрытие документов")
    arr = np.zeros((2, len(ids), 3, 14), dtype=np.int64)
    for i, d in enumerate(ids):
        pred = {(c.Mention(*r[:3]), c.Mention(*r[3:6]), r[6]) for r in record[d]}
        for k, edges in enumerate([gold[d], pred, pred & gold[d]]):
            for a, b, r in edges:
                if not 1 <= r <= 14:
                    raise ValueError("Class ID")
                arr[0, i, k, r - 1] += 1
                if not c.nesting_kind(a, b):
                    arr[1, i, k, r - 1] += 1
    return arr


def evaluate(root, spec):
    from crossval.report import f1

    from .report import paired, score

    hashes = finished(root, spec)
    if len(hashes) != len(spec["jobs"]):
        raise RuntimeError("Не все предсказания зафиксированы")
    stamp = lock(
        root / "predictions_locked.json", dict(plan=sha(root / "plan.json"), models=hashes)
    )
    if (root / "evaluation.json").exists():
        result = read(root / "evaluation.json")
        if result["locked"] != stamp or any(sha(root / k) != v for k, v in result["files"].items()):
            raise RuntimeError("Итоговый отчёт изменился")
        return result
    import core as c

    if audit(spec["smoke"]) != spec["split"]:
        raise ValueError("Split changed")
    split = "dev" if spec["smoke"] else "test"
    _, entities, gold = c.load_split(WORK / spec["split"]["folder"], split)
    ids = spec["folds"][0]["dev"] if spec["smoke"] else sorted(entities)
    name = "smoke_dev" if spec["smoke"] else "test"
    seeds = []
    classes = []
    models = []
    pairs = []
    raw = defaultdict(dict)
    arrays = {}
    for j in spec["jobs"]:
        p = root / "jobs" / j["name"]
        s = read(p / "summary.json")
        family = j["family"]
        a = counters(ids, read(p / "predictions.json"), gold)
        raw[family][j["seed"]] = a
        arrays[j["name"]] = a
        m = c.summarize_counts(a[0])
        seeds.append(
            dict(
                family=family,
                seed=j["seed"],
                macro_f1=m["macro_f1"],
                micro_f1=m["micro_f1"],
                params=s["params"],
                dev_macro=s["best"]["f1"],
                epoch=s["best"]["epoch"],
                threshold=s["best"]["threshold"],
            )
        )
    if c.RELATIONS[1] != "ABBREVIATION":
        raise ValueError("Label order")
    selected = spec["selection"]["selected"]
    for family, byseed in raw.items():
        a = np.stack([byseed[s] for s in sorted(byseed)])
        all_counts = a[:, 0].sum(1)
        macro = score(all_counts, "macro")
        g, p, t = all_counts.sum(-1).T
        models.append(
            dict(
                family=family,
                selected_by_cv=family == selected,
                seeds=len(a),
                macro_f1=float(macro.mean()),
                sd=float(macro.std(ddof=1)) if len(a) > 1 else "",
                micro_f1=float(score(all_counts, "micro").mean()),
                micro_precision=float((t / np.maximum(p, 1)).mean()),
                micro_recall=float((t / np.maximum(g, 1)).mean()),
                macro_no_abbreviation=float(score(all_counts[:, :, 1:], "macro").mean()),
                disjoint_micro=float(score(a[:, 1].sum(1), "micro").mean()),
                params=next(r["params"] for r in seeds if r["family"] == family),
            )
        )
        for ix, label in enumerate(c.RELATIONS[1:]):
            g, p, t = all_counts[:, :, ix].T
            classes.append(
                dict(
                    family=family,
                    relation=label,
                    support=int(g[0]),
                    f1=f1(all_counts)[:, ix].mean(),
                    precision=(t / np.maximum(p, 1)).mean(),
                    recall=(t / np.maximum(g, 1)).mean(),
                )
            )
    contrasts = [(selected, b) for b in raw if selected != b] + [
        ("gap_mix", "mix"),
        ("mix", "hard"),
        ("gap_mix", "hard"),
        ("hard", "joint"),
    ]
    for a, b in dict.fromkeys(contrasts):
        common = sorted(set(raw[a]) & set(raw[b]))
        x, y = [np.stack([raw[f][s][0] for s in common]) for f in [a, b]]
        for metric in ("macro", "micro"):
            pairs.append(
                dict(
                    family=a,
                    reference=b,
                    metric=metric,
                    matched_seeds=" ".join(map(str, common)),
                    **paired(x, y, metric, not spec["smoke"]),
                )
            )
    files = []
    for file, rows in [
        (name, models),
        ("per_seed", seeds),
        ("classes", classes),
        ("paired", pairs),
    ]:
        table(root / (file + ".csv"), rows)
        files.append(file + ".csv")
    with (root / "counts.tmp").open("wb") as f:
        np.savez_compressed(f, ids=np.array(ids), **arrays)
    (root / "counts.tmp").replace(root / "counts.npz")
    files.append("counts.npz")
    result = dict(
        split=name,
        previous_test_access=not spec["smoke"],
        documents=len(ids),
        unique_gold=sum(len(gold[d]) for d in ids),
        selected_by_cv=selected,
        models=models,
        locked=stamp,
        files={k: sha(root / k) for k in files},
    )
    save(root / "evaluation.json", result)
    return result
