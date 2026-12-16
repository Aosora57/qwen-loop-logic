"""Tests for shared resampling and paired differences without reading experiment data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_effect as be
from verify_decision import intervals


class BudgetTest(unittest.TestCase):
    def test_paired(self):
        rows = {}
        for arm, k, ranks, loss in [("B0", 1, [2, 1], .8), ("E0", 1, [1, 2], .6),
                                   ("E0", 3, [2, 1], .7), ("R3B", 1, [2, 1], .5),
                                   ("R3B", 3, [1, 1], .3)]:
            rows[arm, 42, k] = dict(rank=np.array(ranks), nll=np.full(2, loss), brier=np.full(2, loss/2))
        d = be.effects(rows, [42])
        np.testing.assert_allclose(d["两者增益之差"][0], [[200, -.3, -.15], [-100, -.3, -.15]])
        np.testing.assert_allclose(d["两者增益之差"], d["R3B − E0，K3"] - d["R3B − E0，K1"])

    def test_cluster_intervals(self):
        groups = ["x", "x", "y", "z", "w", "p"]
        net = np.array([[2, -2, 1, 0, -1, -1], [0, 0, 1, 1, -1, 1]])
        x = np.stack([100*net, -net, net/2], axis=-1)
        bounds = be.paired_ci(dict(a=x, b=-x), groups)
        np.testing.assert_allclose(bounds["a"][0], intervals(net, groups)[0], atol=.000051)
        np.testing.assert_allclose(bounds["a"], -bounds["b"][:, ::-1])
        np.testing.assert_allclose(be.paired_ci(dict(a=x), ["same"]*6)["a"][:, 0], x.mean((0, 1)))


if __name__ == "__main__":
    unittest.main()
