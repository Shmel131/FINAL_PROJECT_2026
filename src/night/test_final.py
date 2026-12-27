import tempfile
import unittest
import zipfile
from pathlib import Path

from .final import MIX, SPEC, check_file, design, pack, read, save, summarize, table


class FinalTests(unittest.TestCase):
    def test_frozen_design(self):
        manifest = read(SPEC)
        jobs = design(manifest)
        self.assertEqual(len(jobs), 33)
        self.assertEqual(len({e["sha256"] for cfg, e in jobs.values()}), 33)
        self.assertEqual(sum(cfg["family"] == MIX for cfg, e in jobs.values()), 9)
        first = next(iter(jobs))
        manifest["entries"][first]["source"] = "night"
        self.assertRaises(ValueError, design, manifest)

    def test_check_file(self):
        self.assertRaises(ValueError, check_file, SPEC, "0" * 64)

    def test_export_and_pairing(self):
        jobs = design(read(SPEC))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            rows = []
            for name, (cfg, entry) in jobs.items():
                out = path / "jobs" / name
                out.mkdir(parents=True)
                for f in ("counts.json", "record.json", "predictions.tsv", "best.pt"):
                    (out / f).write_text("fixture")
                rows.append(
                    {
                        "job": name,
                        "family": cfg["family"],
                        "seed": cfg["seed"],
                        "test_macro": 0.51 if cfg["family"] == MIX else 0.50,
                    }
                )
            self.assertRaises(ValueError, summarize, path, rows[:-1])
            self.assertRaises(ValueError, summarize, path, rows + rows[:1])
            summarize(path, rows)
            self.assertIn(",9,1.0", (path / "paired.csv").read_text())
            table(path / "comparison.csv", rows)
            for f in ("manifest", "environment", "status"):
                save(path / (f + ".json"), {})
            pack(path, rows)
            with zipfile.ZipFile(path / "results.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()), 105)
                self.assertFalse(any(p.endswith(".pt") for p in z.namelist()))
