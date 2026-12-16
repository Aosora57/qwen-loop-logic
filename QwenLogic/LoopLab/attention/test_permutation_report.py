"""In-memory NumPy checks. No real run artifacts or model required."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import permutation_report as pr


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(["Q1", "Q2", "Q3", "excluded"])
        self.gold = np.array([0, 0, 0, 0])
        self.groups = np.array([1, 1, 7, 11])
        self.keep = np.array([True, True, True, False])
        # Q1 flips only because of tied highest scores. Q2 changes on one
        # order. Q3 has constant winners but varying non-winning scores.
        content = np.tile(np.array([2., 1., 0., 0.], dtype=np.float32), (4, 4, 1))
        content[0, :, 1] = 2.
        content[1, 1, 1] = 3.
        content[2, :, 1] = [1., .5, .75, 1.5]
        content[3, 2, 3] = 1000.
        positions = np.take_along_axis(content, pr.perm.ORDERS[None], axis=2)
        _, outputs = pr.perm.analyze(positions, self.gold, self.keep)
        self.archive = dict(outputs, ids=self.ids, gold=self.gold, groups=self.groups)
        self.original = positions[:, 0].copy()

    def verified(self, archive):
        return pr.verify_mapping(archive, self.ids, self.gold, self.groups, self.keep, self.original)

    def test_mapping_filter_ties_and_max_pair_span(self):
        metrics, checked = self.verified(self.archive)
        diag = pr.diagnostics(metrics, checked, self.gold, self.keep)
        self.assertEqual(metrics["tied_max_count"], 4)
        self.assertEqual(diag["pred"][0].tolist(), [0, 1, 0, 0])
        self.assertEqual(diag["spread"].tolist(), [0, 2, 1])
        self.assertEqual(diag["flip_pairs"].mean(0).tolist(), [.5, .5, 0])
        self.assertEqual(diag["all_correct"].tolist(), [False, False, True])
        text = pr.render("source", "perm", 42, dict(B0=diag), self.ids[self.keep],
                         self.groups[self.keep], 1, details=True)
        self.assertIn("|Q1|ABAA|", text)
        self.assertIn("|Q2|ABAA|", text)
        self.assertNotIn("Q3", text)
        self.assertNotIn("excluded", text)

    def test_reject_inconsistent_artifacts(self):
        for key in self.archive:
            with self.subTest(key=key), self.assertRaises(ValueError):
                altered = {k: v.copy() for k, v in self.archive.items()}
                if key == "ids":
                    altered[key][0] = "Q4"
                elif key == "keep":
                    altered[key][:] = True
                else:
                    altered[key].flat[0] += 1
                self.verified(altered)
        self.original[-1, 0] += 1  # ABCD must also match before exclusions.
        with self.assertRaisesRegex(ValueError, "ABCD"):
            self.verified(self.archive)

    def test_paired_ci_preserves_fractional_rates_and_clusters(self):
        old = dict(flip_pairs=np.array([[1,1,0], [0,0,0]]*3, dtype=bool), all_correct=np.array([False, True, True]))
        new = dict(flip_pairs=np.zeros((6,3), dtype=bool), all_correct=np.ones(3, dtype=bool))
        result = dict(B0=old, R2A=new)
        left, right, hit, flip = next(pr.intervals(result, self.groups[self.keep]))
        self.assertEqual((left, right), ("R2A", "B0"))
        self.assertEqual(hit["pp"], 33.3333)
        self.assertEqual(hit["ci95"], [0, 50])
        self.assertEqual(flip["pp"], -33.3333)
        self.assertEqual(flip["ci95"], [-50, 0])
        result = {name: new for name in pr.DEFAULT}
        pairs = list(pr.intervals(result, self.groups[self.keep]))
        self.assertEqual(len(pairs), 5)
        self.assertTrue(all(r["ci95"] == [0, 0] for pair in pairs for r in pair[2:]))

    def test_run_validation(self):
        for arms in ([], ["B0", "B0"], ["../B0"]):
            with self.assertRaises(ValueError):
                pr.build("decision01", "permdecision01", arms, 42)


if __name__ == "__main__":
    unittest.main()
