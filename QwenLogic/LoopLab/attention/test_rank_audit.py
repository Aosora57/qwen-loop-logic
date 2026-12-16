"""Synthetic CPU tests for stable rankings, sign conventions, and paired counts."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_audit as audit


class RankAuditTests(unittest.TestCase):
    def test_ties_and_gaps(self):
        s = audit.rank_scores([[1, 1, 1, 1], [3, 2, 1, 0], [0, 1, 2, 5]], [2, 1, 3])
        self.assertEqual(s["rank"].tolist(), [3, 2, 1])
        self.assertEqual(s["pred"].tolist(), [0, 0, 3])
        self.assertEqual(s["gold_gap"].tolist(), [0, -1, 3])
        self.assertEqual(s["margin"].tolist(), [0, 1, 3])
        m = audit.metrics(s)
        self.assertAlmostEqual(m["mrr"], (1/3 + 1/2 + 1) / 3)
        self.assertEqual(m["top2"], 2/3)
        self.assertEqual(m["ties"], 1)
        self.assertEqual(m["top_ties"], 1)

    def test_probabilities(self):
        m = audit.metrics(audit.rank_scores(np.zeros((4, 4)), [0, 1, 2, 3]))
        self.assertAlmostEqual(m["nll"], np.log(4))
        self.assertEqual(m["brier"], .75)
        self.assertEqual(m["ece10"], 0)
        with self.assertRaises(ValueError):
            audit.rank_scores([[0, 0, 1, np.nan]], [2])

    def test_count_direction(self):
        a = audit.rank_scores([[2, 1, 0, 0]] * 3, [1, 0, 2])
        b = audit.rank_scores([[0, 1, 0, 0], [0, 2, 1, 0], [4, 2, 1, 0]], [1, 0, 2])
        t = audit.transitions(audit.stack([a, a]), audit.stack([b, b]))
        self.assertEqual(t["fixed_from2"], 2)
        self.assertEqual(t["spoiled_to2"], 0)
        self.assertEqual(t["spoiled"], 2)
        self.assertEqual(t["unique_fixed"], 1)
        self.assertEqual(t["same_wrong_stronger"], 2)
        self.assertEqual(t["matrix"][0][2], 2)
        self.assertEqual(t["delta_pp"], 0)


if __name__ == "__main__":
    unittest.main()
