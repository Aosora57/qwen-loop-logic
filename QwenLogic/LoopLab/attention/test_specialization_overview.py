"""Synthetic CPU checks. No experiment files are required."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import specialization_overview as overview


class OverviewTest(unittest.TestCase):
    def setUp(self):
        self.gold = np.zeros(4, dtype=int)
        self.groups = [1, 1, 2, 3]
        self.seeds = [42, 43, 44]
        self.cells = {}
        for arm in overview.PRIMARY:
            self.cells[arm] = [dict(pred=[0, 0, 1, 1], low=[0, 0, 1, 1], cost=10, nll=.85, brier=.5)
                               for _ in self.seeds]
        for r, pred in zip(self.cells["S6H"], ([0]*4, [1, 1, 1, 0], [0, 0, 1, 1])):
            r.update(pred=pred, low=[1, 1, 1, 1])

    def test_pairing_and_subset(self):
        s = overview.analyze(self.cells, self.gold, self.groups, self.seeds)["S6H"]
        self.assertEqual(s["correct"], [4, 1, 2])
        self.assertEqual(s["b0"]["fixed"], [2, 1, 0])
        self.assertEqual(s["b0"]["spoiled"], [0, 2, 0])
        self.assertEqual(s["self"]["fixed"], s["correct"])
        self.assertEqual(s["later"]["each"], [-25, 0])
        self.assertEqual(s["later"]["pp"], -12.5)
        self.assertGreater(s["b0"]["pp"], 0)
        self.assertIn("仅种子 43、44", overview.render(self.cells, self.gold, self.groups, self.seeds))

    def test_primary_and_single(self):
        data = {a: [rows[0]] for a, rows in self.cells.items()}
        md = overview.render(data, self.gold, self.groups, [42])
        self.assertNotIn("仅种子 43、44", md)
        for arm, k in (("S6H", 2), ("R3B", 3), ("S4A", 3), ("S1S", 3), ("B0", 1)):
            self.assertIn(f"| {arm} | K{k} |", md)

    def test_invalid(self):
        for seeds in ([], [41], [42, 42], [44, 43]):
            with self.assertRaises(ValueError):
                overview.load(seeds)
        self.cells["S4A"].pop()
        with self.assertRaisesRegex(ValueError, "rectangle"):
            overview.analyze(self.cells, self.gold, self.groups, self.seeds)


if __name__ == "__main__":
    unittest.main()
