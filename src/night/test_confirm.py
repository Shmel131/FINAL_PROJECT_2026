import tempfile
import unittest
from pathlib import Path

from .confirm import CONTROLS, MIX, REPLICATION, SINGLE, compare, confirm_plan, controls
from .plan import keep, plan, save


class ConfirmTests(unittest.TestCase):
    def test_matched_design(self):
        jobs = confirm_plan()
        self.assertEqual(len(jobs), 18)
        self.assertTrue(set(jobs).isdisjoint(plan()))
        self.assertEqual(keep({k: {"config": v} for k, v in jobs.items()}), set(jobs))
        for s in REPLICATION:
            a = jobs[f"{MIX}_s{s}"]
            b = jobs[f"{SINGLE}_s{s}"]
            self.assertEqual((a["temperature"], a["alpha"], a["depth"]), (1, 0.75, 3))
            self.assertEqual((a["teachers"], b["teachers"]), ([42, 101, 202], [42]))
            self.assertEqual({k for k in a if a[k] != b[k]}, {"family", "name", "teachers"})

    def test_paired_and_control_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            save(
                out / "plan.json",
                {"sources": {"id": 1}, "cpu": False, "smoke": False, "jobs": plan()},
            )
            save(out / "status.json", {"state": "complete", "completed": 144})
            for family in CONTROLS:
                for seed in REPLICATION:
                    name = f"{family}_s{seed}"
                    folder = out / "jobs" / name
                    folder.mkdir(parents=True)
                    row = {"f1": 0.55}
                    save(
                        folder / "summary.json",
                        {"config": plan()[name], "history": [row], "best": row},
                    )
            self.assertRaises(ValueError, controls, {"id": 2}, out)
            baseline = controls({"id": 1}, out)
            self.assertRaises(ValueError, compare, out, {}, baseline)
            items = {
                k: {"best": {"f1": 0.56 if cfg["family"] == MIX else 0.54}}
                for k, cfg in confirm_plan().items()
            }
            pairs = compare(out, items, baseline)
            self.assertAlmostEqual(pairs[0]["delta_pp"], 1)
            self.assertAlmostEqual(pairs[1]["delta_pp"], 2)
            self.assertEqual(pairs[0]["wins"], 9)
            self.assertEqual(pairs[2]["wins"], 0)
            self.assertEqual(len((out / "matched.csv").read_text().splitlines()), 10)
