"""Pure NumPy checks for grouped out-of-fold temperature fitting."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_calibration as cal


class TemperatureTest(unittest.TestCase):
    def test_known_optimum_and_bounds(self):
        z = np.tile([2, 0, 0, 0], (4, 1))
        # P(A)=3/4 requires exp(2 beta)=9.
        beta = cal.fit_inverse(z, np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(beta, np.log(9)/2, places=10)
        self.assertEqual(cal.fit_inverse(z, np.zeros(4, int)), 10)
        self.assertEqual(cal.fit_inverse(z, np.ones(4, int)), .01)
        self.assertEqual(cal.fit_inverse(z*0, np.ones(4, int)), 1)

    def test_decision_main_budgets_and_direction(self):
        base = np.tile([.6, 1.5, .6, .95, .5, 2., 3.], (3, 1))
        data = dict(B0=base, R3A=base.copy(), R3B=base.copy(), E0=base.copy())
        data["R3A"][2, 3] -= .04
        data["R3B"][0, 3] -= .03
        data["E0"][0, 3] -= .02
        md = cal.render("unit", "example", [42, 43, 44], data, [10]*5, decision_mode=True)
        self.assertIn("|R3A@K1|", md)
        self.assertIn("|R3B@K3|", md)
        self.assertIn("|R3A − B0|44|+0.000000|+0.000000|-0.040000|", md)
        self.assertIn("|R3B − E0|42|+0.000000|+0.000000|-0.010000|", md)

    def test_stem_assignment(self):
        stems = np.repeat(np.arange(16), [1, 2] * 8)
        folds = cal.split_groups(stems)
        for stem in np.unique(stems):
            self.assertEqual(len(set(folds[stems == stem])), 1)
        np.testing.assert_array_equal(folds, cal.split_groups(stems[::-1])[::-1])
        self.assertEqual(set(folds), set(range(5)))

    def test_heldout_labels_do_not_affect_fit(self):
        folds = np.repeat(np.arange(5), 4)
        gold = np.tile([0, 0, 0, 1], 5)
        z = np.tile([2, 0, 0, 0], (len(gold), 1)).astype(np.float32)
        a, ta = cal.crossfit(z, gold, folds)
        gold[folds == 2] = 1
        b, tb = cal.crossfit(z, gold, folds)
        self.assertEqual(ta[2], tb[2])
        self.assertNotEqual(ta[0], tb[0])
        np.testing.assert_array_equal(a[folds == 2], b[folds == 2])
        np.testing.assert_array_equal(a.argmax(1), z.argmax(1))


if __name__ == "__main__":
    unittest.main()
