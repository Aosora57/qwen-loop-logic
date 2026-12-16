"""In-memory CPU tests for cross-run pairing and routing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import tree_distill_report as tc


def cell(candidate):
    pred = np.array([0, 1, 0, 0] if candidate else [1, 0, 1, 0])
    scores = dict(gold=np.zeros(4, int), pred=pred, rank=pred + 1, nll=pred.astype(float), brier=pred * 0.5)
    cost = dict(train_tokens=50, params=30, new_params=5, layer_tokens=4200, chosen=2, train_seconds=25,
                train_peak_gib=10, eval_peak_gib=2, latency={"1": {"ms_per_sample": .1}},
                eval_gpu="gpu0", deterministic=True)
    displayed = np.array([[0, 0, 0, 0], [1, 1, 1, 1]] if candidate else [[1, 0, 0, 0], [0, 1, 0, 1]])
    logits = np.eye(4)[displayed]
    orders = tc.pr.perm.ORDERS
    logits = np.take_along_axis(logits, orders[None], axis=2)
    keep, gold = np.ones(2, bool), np.zeros(2, int)
    metrics, data = tc.pr.perm.analyze(logits, gold, keep)
    return scores, cost, tc.pr.diagnostics(metrics, data, gold, keep)


class TreeDistillReportTest(unittest.TestCase):
    def test_pairing(self):
        groups = np.array([4, 7, 7, 10])
        p = tc.compare(cell(True), cell(False), groups, np.array([True, True, False, False]))
        self.assertEqual((p["fixed"], p["spoiled"], p["changed"]), ([2], [1], 3))
        self.assertEqual((p["pp"], p["nll"], p["brier"]), (25, -.25, -.125))
        self.assertEqual(p["all"]["pp"], 50)
        self.assertAlmostEqual(p["flip"]["pp"], -100 * 7 / 12, places=4)

    def test_cross_run_and_report(self):
        data = ([dict(stem_group=i) for i in range(4)], {}, np.array([True, True, False, False]), {})
        timing = dict(batch_count=267, train_tokens=50, layer_tokens=1400, seconds=1, peak_gib=1)
        cache = dict(kept=3, n=4, run_id="cache", cache_sha256="sha", seconds_including_tokenization=2,
                     peak_gib=1, costs={name: timing for name in tc.pr.perm.NAMES})
        with patch.object(tc.student.dt.tr, "load_chinese_splits", return_value=([], [], [])), \
             patch.object(tc.student, "load_cache", return_value=(None, {}, cache)), \
             patch.object(tc, "inputs", return_value=data), patch.object(tc, "load_cell",
                side_effect=lambda run, perm, arm, *rest: cell(arm == "S5")) as load:
            md, obj = tc.build("new", "old", "newperm", "oldperm", 42)
        self.assertEqual([call.args[:3] for call in load.call_args_list],
                         [("old", "oldperm", a) for a in tc.CONTROLS] + [("new", "newperm", "S5")])
        self.assertIn("sha", md)
        self.assertIn("mean", obj["paired"]["B0"])
        tc.json.dumps(obj, allow_nan=False)
        self.assertIn("|R2C|+25.0000|", md)
        self.assertIn("保留 2 题", md)
        self.assertIn("|B0|-12.5000|", md)
        with self.assertRaises(ValueError):
            tc.build("../bad", "old", "newperm", "oldperm", 42)

    def test_mismatched_gpu_and_permutation(self):
        scores, cost, diag = cell(True)
        data = ([], {}, np.array([True, True, False, False]), {})
        with patch.object(tc.dr, "load", return_value=({1: scores}, cost)), \
             patch.object(tc.pr, "load", return_value=diag):
            with self.assertRaisesRegex(ValueError, "GPU"):
                tc.load_cell("new", "newperm", "B0", 42, data, {"timing_gpu": "other"})
            diag["pred"][0, 0] = 1
            with self.assertRaisesRegex(ValueError, "ABCD"):
                tc.load_cell("new", "newperm", "B0", 42, data, {})


if __name__ == "__main__":
    unittest.main()
