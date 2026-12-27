"""Run with python -m unittest parallel.tests. Does not load weights or contact the network."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from bridge.main import guard
from night.plan import save

from .design import ARMS, BLOCKS, choose_speed, dependency, jobs, safe_slots
from .main import pick
from .model import attend, outside
from .report import pack, paired


class ExperimentTests(unittest.TestCase):
    def test_schedule(self):
        rows = jobs([dict(fold=i) for i in range(1, 6)], False)
        self.assertEqual([sum(j["block"] <= b for j in rows) for b in BLOCKS], [70, 180, 400])
        self.assertEqual(len(set(j["name"] for j in rows)), 400)
        self.assertEqual(sum(j["retain"] for j in rows), 11)
        self.assertEqual(sum(j["family"] == "joint" for j in rows), 15)
        seen = set()
        for j in rows:
            self.assertTrue(set(dependency(j)) <= seen)
            seen.add(j["name"])
        for name in ARMS:
            self.assertEqual(sum(j["family"] == name for j in rows), 35)

    def test_dispatch(self):
        rows = jobs([dict(fold=1)], True)
        active = {0: rows[0]["name"], 1: rows[1]["name"]}
        self.assertEqual(pick(rows[2:], set(), active, 2)["family"], "gap_hard")
        mix = next(j for j in rows if j["family"] == "gap_mix")
        self.assertIsNone(pick([mix], set(active.values()), {}, 2))
        self.assertEqual(pick([mix], set(dependency(mix)), {}, 2), mix)

    def test_limits(self):
        self.assertEqual(choose_speed({1: 20, 2: 32, 3: 33}), 2)
        self.assertEqual(choose_speed({1: 20, 2: 29, 3: 35}), 3)
        self.assertEqual(choose_speed({1: 35, 2: 30, 3: 25}), 1)
        self.assertEqual([safe_slots(x) for x in (14000, 20000, 30000)], [1, 2, 3])
        with self.assertRaises(RuntimeError):
            safe_slots(10000)
        for row in ([78, 170, 200, 98, 1500, 30000], [49, 190, 230, 93, 1500, 30000]):
            with self.assertRaises(RuntimeError):
                guard(row, 10, True)

    def test_attention(self):
        tokens = torch.arange(6.0).view(6, 1).requires_grad_()
        key = torch.ones(6, 2, requires_grad=True)
        q = torch.zeros(3, 2, requires_grad=True)
        out = attend(tokens, key, q, torch.tensor([[1, 4], [0, 0], [3, 4]]))
        torch.testing.assert_close(out[:, 0], torch.tensor([2.0, 0.0, 3.0]))
        out.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertEqual(tokens.grad[0, 0].item(), 0.0)
        self.assertEqual(tokens.grad[5, 0].item(), 0.0)

    def test_windows(self):
        d = SimpleNamespace(
            token_ix=[(1, 3), (7, 9), (20, 22)], pairs=np.array([[0, 1], [1, 0], [1, 2]])
        )
        self.assertEqual(
            outside(d, np.arange(3), 24).tolist(), [[0, 1, 10, 18], [0, 1, 10, 18], [0, 7, 23, 24]]
        )

    def test_bootstrap(self):
        x = np.ones((3, 7, 3, 13), dtype=int)
        y = x.copy()
        y[:, :, 2] = 0
        for metric in ("macro", "micro"):
            r = paired(x, y, metric, True)
            self.assertEqual((r["wins"], r["doc_low"], r["doc_high"]), (3, 100.0, 100.0))

    def test_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "jobs" / "x"
            p.mkdir(parents=True)
            (p / "best.pt").write_bytes(b"weights")
            (p / "resume.pt").write_bytes(b"optimizer")
            (root / "teacher_f1_s42.pt").write_bytes(b"cache")
            save(p / "history.json", [])
            with zipfile.ZipFile(pack(root, dict(folds=[], jobs=[dict(name="x")]))) as z:
                self.assertEqual(z.namelist(), ["jobs/x/history.json"])


if __name__ == "__main__":
    unittest.main()
