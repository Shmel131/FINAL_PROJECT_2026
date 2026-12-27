import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F

import train

from .main import check_gpu, choose
from .plan import pack, plan, save, update
from .worker import objective


class NightTests(unittest.TestCase):
    def test_plan(self):
        jobs = plan()
        self.assertEqual(len(jobs), 144)
        self.assertEqual(sum(c["group"] == "main" for c in jobs.values()), 21)
        for n, cfg in jobs.items():
            self.assertEqual(n, cfg["name"])
            self.assertIn(cfg["depth"], range(4))
            self.assertEqual(cfg["epochs"], 24)
            self.assertNotIn("test", cfg)
        self.assertEqual(jobs["mix_s42"]["teachers"], [42, 101, 202])

    def test_loss(self):
        x = torch.randn(6, 15, requires_grad=True)
        y = torch.arange(6)
        w = torch.linspace(0.5, 2, 15)
        a, b = torch.randn(6, 15), torch.randn(6, 15)
        cfg = plan()["kd42_s101"]
        self.assertTrue(
            torch.allclose(objective(x, y, w, cfg, [a]), train.objective(x, y, w, None, a))
        )
        hard = objective(x, y, w, cfg, [])
        soft = (F.softmax(a / 2, -1) + F.softmax(b / 2, -1)) / 2
        ref = 0.5 * hard + 2 * F.kl_div(F.log_softmax(x / 2, -1), soft, reduction="batchmean")
        actual = objective(x, y, w, cfg, [a, b])
        self.assertTrue(torch.allclose(actual, ref))
        actual.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_pilot_and_guard(self):
        self.assertEqual(choose(20, 20.9), 1)
        self.assertEqual(choose(20, 21.5), 2)
        check_gpu([65, None, 200, 99, 7000, 24000], True)
        for temp, limit in [(78, 200), (55, 250), (None, 200)]:
            self.assertRaises(RuntimeError, check_gpu, [temp, 130, limit, 80, 100, 31000])

    def test_retention_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (name, cfg) in enumerate(list(plan().items())[:30]):
                folder = root / "jobs" / name
                folder.mkdir(parents=True)
                row = dict(f1=i / 40, threshold=0.1, micro=0.5, epoch=1, seconds=2.0)
                save(folder / "summary.json", dict(config=cfg, history=[row], best=row, params=31))
                (folder / "best.pt").touch()
                (folder / "resume.pt").touch()
            for _ in range(2):
                update(root)
                pack(root)
            self.assertEqual(len(list(root.glob("jobs/*/best.pt"))), 25)
            self.assertEqual(len(list(root.glob("jobs/*/resume.pt"))), 0)
            self.assertTrue((root / "jobs" / "hard_s42" / "best.pt").exists())
            with zipfile.ZipFile(root / "results.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
                self.assertIn("means.csv", z.namelist())
