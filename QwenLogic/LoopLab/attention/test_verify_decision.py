"""Synthetic independent audit tests. No checkpoint or GPU access."""
import csv
import io
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_decision as audit


class AuditTest(unittest.TestCase):
    def test_stable_ties_and_probabilities(self):
        uniform = audit.score(np.zeros((4, 4)), np.arange(4))
        np.testing.assert_array_equal(uniform["rank"], [1, 2, 3, 4])
        self.assertAlmostEqual(uniform["nll"], np.log(4))
        self.assertEqual(uniform["brier"], .75)
        extreme = audit.score([[1200, 0, -1200, -1200]], np.array([3]))
        self.assertEqual(extreme["nll"], 2400)
        self.assertEqual(extreme["brier"], 2)
        with self.assertRaises(ValueError):
            audit.score([[0, 1, 2, np.nan]], np.array([0]))

    def test_csv_order_and_labels(self):
        y = np.array([0, 1])
        scores = audit.score(np.zeros((2, 4)), y)
        lines = ["dev,a,42,E0,3,A,A,1,1", "dev,b,42,E0,3,B,A,0,2"]

        def verify(content):
            reader = csv.reader(io.StringIO("\n".join(content)))
            audit.check_rows(reader, ["a", "b"], y, 42, "E0", 3, scores)

        verify(lines)
        for wrong in (lines[::-1], lines[:1], [lines[0], lines[1][:-1]+"3"],
                      [lines[0], lines[1].replace(",B,", ",C,")]):
            with self.assertRaises(ValueError):
                verify(wrong)

    def test_cluster_bootstrap_and_direction(self):
        # One shared stem means each draw contains the same two questions.
        gold = np.array([0, 0])
        new = np.array([[0, 0], [1, 2]])
        old = np.array([[1, 1], [0, 1]])
        pair = audit.compare(new, old, gold, [19, 19])
        self.assertEqual(pair["ci95"], [25, 25])
        self.assertEqual(pair["ci975"], [25, 25])
        self.assertEqual(pair["changed_each"], [2, 2])
        self.assertEqual(pair["fixed"], [2, 0])
        self.assertEqual(pair["spoiled"], [0, 1])
        self.assertEqual(pair["unchanged_wrong_by_seed"], [0, 1])
        # Two stems give extremes when either is selected twice.
        self.assertEqual(audit.compare(new, old, gold, [19, 20])["ci95"], [0, 50])

    def test_required_pairs(self):
        pairs = audit.pairs(["E0", "R1AL", "R1A", "R2D", "R2C", "R3B"])
        for label in ("R2D@K3 - R2C@K1", "R2D@K3 - R1AL@K3", "R3B@K3 - E0@K3",
                      "R1AL@K3 - R1AL@K1", "R1AL@K3 - R1A@K1"):
            self.assertIn(label, pairs)
        self.assertFalse(any("B0" in name for name in pairs))

    def test_selection_tie_and_incomplete_schedule(self):
        d = dict(n=4, pct=25, correct=1, nll=np.log(4), brier=.75)
        rows = [dict(epoch=i, dev=d, selected=i == 1, layer_tokens=10, peak=1,
                     budget_hist=[0, 267, 0, 0, 0]) for i in range(1, 4)]
        t = dict(chosen=1, history=rows, peak_gib=1, layer_tokens=30)
        args = (audit.strategy("B0"), 42, audit.score(np.zeros((4, 4)), np.arange(4)), 4)
        audit.check_history(t, *args)
        with self.assertRaises(ValueError):
            audit.check_history(dict(t, chosen=3), *args)
        with self.assertRaises(ValueError):
            audit.check_history(dict(t, history=rows[:2]), *args)


if __name__ == "__main__":
    unittest.main()
