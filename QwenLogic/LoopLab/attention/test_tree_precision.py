import argparse
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_precision as tp


class PrecisionTest(unittest.TestCase):
    def test_mapping_shift_and_tie(self):
        z = np.array([3., 1., 4., 2.])[tp.perm.ORDERS]
        row = tp.describe(np.stack([z + np.arange(4)[:, None], np.zeros_like(z)]))
        np.testing.assert_array_equal(row["flip"], [False, True])
        np.testing.assert_array_equal(row["tied"].sum(1), [0, 4])
        np.testing.assert_array_equal(row["span"], [3, 0])
        np.testing.assert_array_equal(row["centered_span"], [0, 0])
        self.assertEqual(row["answers"][0].tolist(), [2] * 4)

    def test_sampling(self):
        keep = np.array([False, True, True, True, True])
        flips = np.array([True, True, False, False, False])
        idx = tp.selection(keep, flips)
        self.assertEqual(len(idx), 2)
        self.assertEqual(idx[0], 1)
        np.testing.assert_array_equal(idx, tp.selection(keep, flips))

    def test_replay_cpu(self):
        import torch
        from attention import decision
        from attention.test_decision import model
        torch.set_num_threads(1)
        net = decision.Decision(model(), "R2C").eval()
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0], [7, 6, 5, 4, 3, 2, 1, 0]])
        items = [(tokens, torch.arange(7).repeat(2, 1), torch.tensor([0, 1]))]
        result = tp.math_replay(net, items, 1, np.array([1]), False)
        self.assertEqual(result.shape, (1, 4, 4))
        self.assertLess(tp.describe(result)["max_abs_vs_abcd"][0], 1e-4)


if __name__ == "__main__":
    unittest.main()
