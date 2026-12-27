import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from crossval.design import ARMS, SEEDS, WORK, documents, jobs, partition, sha
from crossval.main import chunks
from crossval.report import aggregate, completed, f1, pack, paired
from night.plan import save


class CrossValidationTests(unittest.TestCase):
    def test_partitions(self):
        a = {str(i): f"t {i}" for i in range(20)}
        a.update({"aa": "T  2", "z": "held"})
        folds, excluded = partition(a, {"d": " HELD "})
        self.assertEqual(excluded, ["aa", "z"])
        self.assertEqual(partition(dict(reversed(list(a.items()))), {"d": "held"})[0], folds)
        for fold in folds:
            self.assertFalse(set(fold["train"]) & set(fold["holdout"]))
            self.assertEqual(len(fold["holdout"]), 4)
        self.assertEqual(len({x for f in folds for x in f["holdout"]}), 20)

    @unittest.skipUnless(
        (WORK / "data" / "train" / ".complete").exists(), "local corpus not installed"
    )
    def test_pinned_corpus(self):
        folds, drop = partition(documents(WORK / "data", "train"), documents(WORK / "data", "dev"))
        self.assertEqual(drop, ["27030325_ru"])
        self.assertEqual(len({d for f in folds for d in f["holdout"]}), 715)
        for f in folds:
            self.assertEqual([len(f[k]) for k in ("train", "dev", "holdout")], [572, 50, 143])
            self.assertFalse(set(f["train"] + f["holdout"]) & set(f["dev"]))

    def test_design(self):
        work = [j for i in range(1, 6) for j in jobs(i)]
        self.assertEqual(len({j["name"] for j in work}), 435)
        self.assertEqual(sum(j["retain"] for j in work), 3)
        for i in range(1, 6):
            seen = set()
            for j in jobs(i):
                if j["family"] == "joint":
                    seen.add(j["seed"])
                else:
                    self.assertTrue(set(j["teachers"]) <= seen)
                if j["bench"]:
                    self.assertEqual(j["phase"], "solo")
            for a in ARMS:
                self.assertEqual([j["seed"] for j in jobs(i) if j["family"] == a], list(SEEDS))
            dual = [j["name"] for j in jobs(i) if j["phase"] == "dual"]
            x, y = chunks(dual, 2)
            self.assertEqual(len(x), len(y))
            self.assertEqual(set(x) | set(y), set(dual))
            self.assertFalse(set(x) & set(y))

    def test_pairing(self):
        x = np.ones((7, 18, 3, 14))
        y = x.copy()
        y[:, :, 2, :] = 0
        result = paired(x, y, True)
        self.assertEqual(result["wins"], 7)
        self.assertAlmostEqual(result["delta_pp"], 100.0)
        self.assertEqual(result["doc_low"], 100.0)
        self.assertTrue(np.all(f1(y.sum(1)) == 0))
        self.assertEqual(paired(x, x, False)["seed_low"], 0.0)

    def test_commit_and_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = {"jobs": [{"name": "job", "retain": False}]}
            p = root / "jobs/job"
            p.mkdir(parents=True)
            (p / "best.pt").write_bytes(b"fixture")
            save(p / "summary.json", {"config": spec["jobs"][0]})
            self.assertEqual(completed(root, spec), {})
            with self.assertRaises(ValueError):
                aggregate(root, spec)
            (p / "oof.npz").write_bytes(b"partial")
            save(
                p / "finished.json",
                {
                    "job": "job",
                    "summary_sha256": sha(p / "summary.json"),
                    "oof_sha256": sha(p / "oof.npz"),
                },
            )
            self.assertIn("job", completed(root, spec, True))
            with zipfile.ZipFile(pack(root, spec)) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("jobs/job/oof.npz", z.namelist())
                self.assertFalse(any(x.endswith(".pt") for x in z.namelist()))
            (p / "oof.npz").write_bytes(b"corrupted")
            self.assertRaises(ValueError, completed, root, spec, True)
