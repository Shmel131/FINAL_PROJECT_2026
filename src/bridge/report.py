"""Matched OOF comparisons. No metrics on the public test split."""
from collections import defaultdict
import zipfile

import numpy as np

from crossval.report import aggregate, completed, micro
from night.plan import read, save, table
from .protocol import ARMS, SEEDS


def compare_disjoint(a, b, bootstrap):
    delta = 100 * (micro(a.sum(1)) - micro(b.sum(1)))
    result = dict(delta_pp=float(delta.mean()), wins=int((delta > 0).sum()),
                  seeds=len(delta), doc_low="", doc_high="")
    if bootstrap:
        rng = np.random.default_rng(20261221)
        n = a.shape[1]
        data = np.stack([a, b]).sum(-1).transpose(2,0,1,3).reshape(n,-1).astype(float)
        diffs = []
        for _ in range(20):
            freq = rng.multinomial(n, np.full(n,1/n), size=250)
            pooled = (freq @ data).reshape(250, 2, len(delta), 3, 1)
            values = micro(pooled).mean(-1)
            diffs.extend(100*(values[:,0] - values[:,1]))
        result["doc_low"], result["doc_high"] = np.percentile(diffs,[2.5,97.5])
    return result


def summarize(root, spec, through):
    # Only entire seed blocks common to all folds contribute to this summary.
    part = dict(spec, jobs=[j for j in spec['jobs'] if j['block'] <= through])
    if len(completed(root,part)) != len(part['jobs']):
        raise ValueError("Incomplete seed block")
    aggregate(root, part)
    rows = []
    frames = defaultdict(lambda: defaultdict(list))
    for cfg in part["jobs"]:
        path = root/'jobs'/cfg['name']
        done, summary = read(path/'finished.json'), read(path/'summary.json')
        bench = done.get("benchmark",{})
        with np.load(path/'oof.npz', allow_pickle=False) as a:
            if np.any(a['cross'] > a['counts']) or np.any(a['cross'] < 0):
                raise ValueError("Invalid cross-sentence counts")
            arr = np.stack((a['counts'], a['counts']-a['nested'], a['cross']))
        frames[cfg["family"]][cfg['seed']].append((cfg['fold'], arr))
        rows.append(dict(job=cfg['name'], family=cfg['family'], seed=cfg["seed"], fold=cfg["fold"],
                         rank_pairs=sum(e["rank_pairs"] for e in summary["history"]),
                         marked_p50_ms=bench.get('marked_p50_ms',''),
                         marked_p95_ms=bench.get('marked_p95_ms','')))
    table(root/'runtime.csv', rows)
    raw, slices = {}, []
    for family, by_seed in frames.items():
        data = []
        for seed, folds in sorted(by_seed.items()):
            if sorted(i for i,_ in folds) != [f['fold'] for f in part['folds']]:
                raise ValueError('Missing fold')
            data.append(np.concatenate([x for i,x in sorted(folds)],axis=1))
        data = np.stack(data)
        for k,name in enumerate(('all','disjoint','cross_sentence')):
            x = data[:,k].sum(axis=1)
            if not np.all(x[:,0] == x[0,0]):
                raise ValueError("Gold changed")
            g,p,t = x.sum(-1).T
            slices.append(dict(family=family, subset=name, seeds=len(g), gold=int(g[0]),
                               micro_f1=float(micro(x).mean()),
                               precision=float((t/np.maximum(p,1)).mean()),
                               recall=float((t/np.maximum(g,1)).mean())))
        raw[family]=data[:,1]
    table(root/'slices.csv', slices)
    diffs=[]
    for a,b in part['comparisons']:
        if not np.array_equal(raw[a][:,:,0],raw[b][:,:,0]):
            raise ValueError("Disjoint gold changed")
        diffs.append(dict(family=a, reference=b, **compare_disjoint(
            raw[a],raw[b],through>1 and a=='both' and b=='base')))
    table(root/'disjoint_pairs.csv', diffs)
    save(root/'report.json',dict(complete_seeds=SEEDS[:through], n_jobs=len(rows),
         smoke=spec['smoke'], final=through==spec['blocks'][-1],
         groups=list(ARMS), primary=spec['primary'], secondary=spec['secondary']))


def pack(root, spec):
    # Exclusive whitelist. Never include models, source texts, optimizer state or teacher logits.
    tmp = root/'results.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        def put(path):
            if path.is_file() and not path.is_symlink():
                z.write(path, path.relative_to(root).as_posix())
        for name in ('plan.json','status.json','environment.json','report.json','gpu.csv','by_fold.csv',
                     'oof.csv','paired.csv','by_seed.csv','classes.csv','runtime.csv','slices.csv',
                     'disjoint_pairs.csv'):
            put(root/name)
        for fold in spec['folds']:
            put(root/f"coverage_{fold['fold']}.json")
        for cfg in spec['jobs']:
            p = root/'jobs'/cfg['name']
            if (p/'finished.json').is_file():
                for name in ('summary.json','finished.json','oof.npz'):
                    put(p/name)
            else:
                put(p/'history.json')
    tmp.replace(root/'results.zip')
    return root/'results.zip'
