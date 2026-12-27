"""Small regression checks for the experiment. No GPU or network required."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .main import guard
from .model import gap_bounds, pool, rank_loss, rivals
from .protocol import jobs, BLOCKS, ARMS, SEEDS
from .report import compare_disjoint, pack


class BridgeTests(unittest.TestCase):
    def test_schedule(self):
        queue = jobs([dict(fold=i) for i in range(1,6)], False)
        self.assertEqual([sum(j['block'] <= b for j in queue) for b in BLOCKS], [35,95,215,305])
        self.assertEqual(len({j['name'] for j in queue}), 305)
        self.assertEqual(sum(j['retain'] for j in queue), 6)
        for fold in range(1,6):
            group = [j for j in queue if j['fold']==fold]
            self.assertEqual(group[0]['family'], 'joint')
            self.assertEqual(sum(not j['teachers'] for j in group), 1)
            self.assertEqual({(j['family'],j['seed']) for j in group[1:]},
                             {(name,s) for name in ARMS for s in SEEDS})

    def test_text(self):
        d = SimpleNamespace(token_ix=[(0,1),(4,5),(2,2),(0,0)],
                            pairs=np.array([[0,1],[1,0],[0,2],[0,3]]), nesting=np.array([0,0,0,1]))
        b = torch.from_numpy(gap_bounds(d))
        self.assertEqual(b.tolist(), [[2,4],[2,4],[0,0],[0,0]])
        x = torch.arange(6.).view(6,1).requires_grad_()
        out = pool(x,b,False)
        self.assertEqual(out.flatten().tolist(), [2.5,2.5,0.,0.])
        out.sum().backward()
        self.assertEqual(x.grad.flatten().tolist(), [0.,0.,1.,1.,0.,0.])

    def test_hard_rival(self):
        d = SimpleNamespace(pair_labels=np.array([2,0,0,0,0,0,0]),
            pairs=np.array([[0,1],[0,2],[3,1],[3,2],[0,4],[0,5],[0,6]]),
            kinds=np.array([1,2,2,1,3,2,2]), nesting=np.array([0,0,0,0,0,1,0]),
            legal=np.ones((7,15),dtype=bool))
        d.legal[6,2]=False
        # Wrong type, illegal, overlapping or no shared endpoint must all be excluded.
        teacher = np.zeros((7,15))
        teacher[:,2]=[0,20,4,90,90,90,90]
        teacher[1,0]=19
        ids=np.array([1,2,0,4,5,3,6])
        rng=np.random.default_rng(6)
        hard=rivals(d,ids,teacher,'hard',rng)
        self.assertEqual(hard.tolist(), [[2,1,2]])
        for _ in range(20):
            self.assertIn(rivals(d,ids,teacher,'random',rng)[0,1], [0,1])
        logits=torch.zeros(7,15,requires_grad=True)
        rank_loss(logits,hard).backward()
        self.assertLess(logits.grad[2,2], 0)
        self.assertGreater(logits.grad[1,2], 0)
        self.assertEqual(rank_loss(logits,rivals(d,ids[:1],teacher,'hard',rng)).item(),0)

    def test_guard(self):
        ok = [69,189,200,97,4500,24000]
        guard(ok,6,True)
        for index, bad in [(0,78),(2,250),(2,None),(5,2000)]:
            row = ok.copy()
            row[index] = bad
            with self.assertRaises(RuntimeError):
                guard(row,6,True)
        with self.assertRaises(RuntimeError):
            guard(ok,1.4)

    def test_paired(self):
        a=np.ones((3,5,3,14),dtype=int)
        b=a.copy()
        b[:,:,2]=0
        r=compare_disjoint(a,b,True)
        self.assertEqual((r['delta_pp'], r['wins'], r['doc_low'], r['doc_high']), (100.,3,100.,100.))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'jobs'/'x').mkdir(parents=True)
            for name in ['plan.json','teacher_1.pt','jobs/x/best.pt','jobs/x/history.json','text.txt']:
                (p/name).write_text('{}')
            with zipfile.ZipFile(pack(p,dict(folds=[],jobs=[dict(name='x')]))) as z:
                self.assertEqual(set(z.namelist()), {'plan.json','jobs/x/history.json'})


if __name__ == '__main__':
    unittest.main()
