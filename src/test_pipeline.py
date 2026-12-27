"""Small offline checks. The integration test is run.py smoke."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import core
import report
import run
import train


class Tests(unittest.TestCase):
    def test_schedule(self):
        jobs = run.plan()
        self.assertEqual(len(jobs), 20)
        self.assertEqual(len(run.plan(1)), 3)
        for name in ("joint", "g2", "no_graph", "tiny", "tiny_kd"):
            self.assertEqual([x["seed"] for x in jobs.values() if x["name"] == name],
                             [42, 101, 202])

    def test_objectives(self):
        targets = torch.tensor([0, 3, 5])
        weights = torch.linspace(0.5, 2, 15)
        x = torch.randn((3, 15), requires_grad=True)
        reference = torch.nn.functional.cross_entropy(x, targets, weight=weights, label_smoothing=0.04)
        self.assertTrue(torch.allclose(train.objective(x, targets, weights, None), reference))
        for mode, teacher in [(None, None), ("unweighted", None), ("focal", None),
                              (None, torch.randn_like(x))]:
            x.grad = None
            train.objective(x, targets, weights, mode, teacher).backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_graph(self):
        for depth in range(5):
            model = core.GraphRE(None, 768, "joint", depth=depth)
            self.assertEqual(len(model.graph), depth)

    def test_exact_f1(self):
        gold = np.eye(14, dtype=np.int64)
        counts = np.stack((gold, gold, gold), axis=1)
        self.assertEqual(core.summarize_counts(counts)["macro_f1"], 1.)
        counts[:, 2, 0] = 0
        self.assertAlmostEqual(core.summarize_counts(counts)["macro_f1"], 13/14)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as d, patch.object(report, "WORK", Path(d)):
            folder = Path(d)/"runs"/"test_job"
            folder.mkdir(parents=True)
            for name in ("summary.json", "best.pt", "resume.pt", "cache.bin", ".env"):
                (folder/name).write_text("{}")
            report.pack()
            with zipfile.ZipFile(Path(d)/"results.zip") as z:
                self.assertEqual(z.namelist(), ["runs/test_job/summary.json"])
                self.assertIsNone(z.testzip())

    def test_reserve(self):
        with patch("train.shutil.disk_usage") as usage:
            usage.return_value.free = 12*2**30
            self.assertRaises(OSError, train.space, 3)
            self.assertEqual(train.space(1), 12.)


if __name__ == "__main__":
    unittest.main()
