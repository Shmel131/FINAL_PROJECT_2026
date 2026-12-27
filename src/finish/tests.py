"""Local checks. No model downloads, no test corpus required."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from night.plan import save, table

from .design import ARMS, BLOCKS, SEEDS, dependency, jobs
from .heldout import audit, counters, encode, evaluate
from .main import elapsed_limit, pick
from .report import pack, paired
from .selection import choose, refit_plan


class Checks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folds = [
            dict(fold=i + 1, dev=["dev"], holdout=[str(n) for n in range(i, 715, 5)])
            for i in range(5)
        ]
        self.spec = dict(
            jobs=jobs(self.folds, False),
            folds=self.folds,
            smoke=False,
            cpu=False,
            workers=3,
            refit=False,
            baselines=["joint", "hard", "mix", "gap_mix"],
            selection_rule="macro",
            split={},
            blocks=list(BLOCKS),
            refit_seeds=list(SEEDS[:7]),
        )

    def test_plan(self):
        q = self.spec["jobs"]
        self.assertEqual([sum(j["block"] <= b for j in q) for b in BLOCKS], [65, 165, 365, 515])
        names = set()
        for j in q:
            self.assertTrue(set(dependency(j)) <= names)
            names.add(j["name"])
        self.assertEqual(len(names), 515)
        active = {0: q[0]["name"], 1: q[1]["name"]}
        self.assertIsNone(pick(q[2:], set(), active, 2))
        self.assertEqual(pick(q[2:], {q[0]["name"]}, active, 2)["family"], "attention")
        for winner, expected in [("mix", 24), ("gap_mix", 24), ("heads_mix", 31)]:
            choice = dict(families=list(dict.fromkeys(self.spec["baselines"] + [winner])))
            final = refit_plan(self.spec, choice)
            self.assertEqual(len(final["jobs"]), expected)
            self.assertEqual(len(final["folds"][0]["train"]), 715)
            self.assertEqual(sum(j["retain"] for j in final["jobs"]), len(choice["families"]))

    def test_selection_frozen(self):
        p = self.root
        save(p / "plan.json", self.spec)
        save(p / "report.json", dict(complete_seeds=list(SEEDS[:3]), n_jobs=165))
        rows = [
            dict(family=k, seeds=3, oof_macro=0.4 if k == "adaptive_mix" else 0.3) for k in ARMS
        ]
        rows.append(dict(family="joint", seeds=3, oof_macro=0.99))
        table(p / "oof.csv", rows)
        self.assertEqual(choose(p, self.spec)["selected"], "adaptive_mix")
        rows[0]["oof_macro"] = 0.8
        table(p / "oof.csv", rows)
        with self.assertRaises(RuntimeError):
            choose(p, self.spec)

    def test_cutoff(self):
        p = self.root
        save(p / "budget.json", dict(cv_cutoff_unix=0))
        self.assertFalse(elapsed_limit(p, self.spec))
        save(p / "report.json", {})
        self.assertTrue(elapsed_limit(p, self.spec))
        self.assertFalse(elapsed_limit(p, dict(self.spec, refit=True)))
        save(p / "budget.json", dict(cv_cutoff_unix=1e12))
        self.assertFalse(elapsed_limit(p, self.spec))
        (p / "FINALIZE").touch()
        self.assertTrue(elapsed_limit(p, self.spec))

    def test_archive_does_not_contain_weights(self):
        p = self.root
        j = p / "final/jobs/f1_joint_s42"
        j.mkdir(parents=True)
        (j / "best.pt").touch()
        (j / "finished.json").touch()
        (j / "predictions.json").touch()
        with zipfile.ZipFile(pack(p, self.spec)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(len(z.namelist()), 2)
            self.assertTrue(all(f.endswith(".json") for f in z.namelist()))

    def test_cached_test_is_rechecked_without_download(self):
        folder = self.root / "evaluation" / "test"
        folder.mkdir(parents=True)
        (folder / ".complete").touch()
        (folder / "rus-test-ent.tsv").write_bytes(b"changed")
        with patch("finish.heldout.WORK", self.root), patch.dict("sys.modules", {"core": None}):
            with self.assertRaisesRegex(ValueError, "контрольные суммы"):
                audit(False)
            self.assertEqual(audit(True)["name"], "dev_proxy")

    def test_no_early_scoring(self):
        with patch("core.load_split", side_effect=AssertionError()):
            with self.assertRaises(RuntimeError):
                evaluate(self.root, self.spec)

    def test_prediction_roundtrip(self):
        import core as c

        a, b, d = c.Mention(0, 5, "A"), c.Mention(1, 4, "B"), c.Mention(6, 8, "C")
        doc = SimpleNamespace(
            doc_id="doc", mentions=[a, b, d], gold=set(), pairs=np.array([[0, 1], [0, 2], [2, 1]])
        )
        scores = c.Scores((np.array([1, 2, 3]),), (np.array([0.0, 1.0, -1.0]),))
        record = encode([doc], scores, 0.0)
        doc.gold = {(a, b, 1), (d, b, 3), (a, d, 5)}
        x = counters(["doc"], record, {"doc": doc.gold})
        y = c.per_document_counts([doc], scores, 0.0)
        np.testing.assert_array_equal(x[0], y)
        np.testing.assert_array_equal(x[1], y - c.per_document_counts([doc], scores, 0.0, "nested"))
        with self.assertRaises(ValueError):
            encode([doc], scores, 0.0)
        with self.assertRaises(ValueError):
            counters([], record, {})

    def test_bootstrap(self):
        x = np.ones((3, 4, 3, 14), dtype=int)
        y = x.copy()
        y[:, :, 2] = 0
        r = paired(x, y, "macro", True)
        self.assertEqual(
            [r["wins"], r["delta_pp"], r["doc_low"], r["doc_high"]], [3, 100.0, 100.0, 100.0]
        )

    def test_attention_bounds(self):
        import torch

        from .model import attend

        t = torch.arange(12.0).reshape(3, 4).requires_grad_()
        v = attend(t, torch.ones(3, 2), torch.ones(2, 2), torch.tensor([[0, 0], [1, 3]]))
        torch.testing.assert_close(v[0], torch.zeros(4))
        torch.testing.assert_close(v[1], t[1:].mean(0))
        v.sum().backward()
        self.assertTrue(torch.isfinite(t.grad).all())


if __name__ == "__main__":
    unittest.main()
