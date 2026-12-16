"""Small synthetic CPU checks. No filesystem writes."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_report as report


class FrozenReportTest(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((13, 2, 4), dtype=np.float32)
        self.args = (["x", "y"], np.array([0, 1]), np.array([3, 3]), self.z[0].copy())
        self.data = dict(names=list(report.PLAN), ids=self.args[0], gold=self.args[1],
                         groups=self.args[2], logits=self.z)

    def test_reject_corruption(self):
        for field, bad in (("names", self.data["names"][::-1]), ("gold", [1, 1]),
                           ("ids", ["y", "x"]), ("groups", [3, 4])):
            with self.assertRaises(ValueError):
                report.check_arrays(dict(self.data, **{field: bad}), *self.args)
        self.z[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "K1"):
            report.check_arrays(self.data, *self.args)

    def test_seed_pool_and_momentum(self):
        cells = []
        for seed in (42, 43, 44):
            self.z[2, 1, 1] = int(seed != 43)
            scores = report.check_arrays(self.data, *self.args)
            cells.append((scores, dict.fromkeys(report.PLAN, 1.)))
        md = report.render("example", "source", [42, 43, 44], self.args[2], cells)
        self.assertEqual(md.count("|[" + "6, 9]"), 3)
        self.assertEqual(sum(line.startswith("|[") for line in md.splitlines()), 18)
        self.assertEqual(md.count("+50.0000 / +0.0000 / +50.0000|+33.3333|[33.3333, 33.3333]"), 2)

    def test_invalid_timing(self):
        with self.assertRaises(ValueError):
            report.require_timing(dict(batch_count=36, peak_gib=1, seconds=2, ms_per_sample=7), 1562)


if __name__ == "__main__":
    unittest.main()
