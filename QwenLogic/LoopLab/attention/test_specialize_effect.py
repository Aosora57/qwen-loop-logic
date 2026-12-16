"""CPU-only S1 diagnostic tests with temporary synthetic report files."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import specialize_effect as se
from test_specialize_report import prepare


class EffectTest(unittest.TestCase):
    def test_gain_and_switch(self):
        def row(ranks, predictions):
            rank = np.array([ranks]*3)
            return dict(rank=rank, pred=np.array([predictions]*3), nll=rank/10, brier=rank/20)
        x = row([1, 2, 2, 1], [0, 1, 2, 3])
        y = row([2, 1, 2, 1], [3, 2, 1, 3])
        before = row([2, 2, 2, 1], [3, 1, 2, 3])
        scores = {se.BASE: x, "E0@K1": x, "E0@K3": y, "S1A@K1": before, "S1A@K3": x,
                  "S1S@K1": x, "S1S@K3": y}
        d = se.contrasts(scores)
        np.testing.assert_allclose(d["S1A − S1S，增益差"], d["S1A − S1S，K3"] - d["S1A − S1S，K1"])
        np.testing.assert_array_equal(d["S1A − S1S，增益差"][0, :, 0], [200, -100, 0, 0])
        np.testing.assert_array_equal(se.transitions(x, y), [[1]*3, [1]*3, [3]*3, [1]*3])

    def test_load_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root)
            with patch.object(se.sr.verify, "validate_inputs"):
                se.sr.build("probe", "unit", [42], root/"probe/reports/unit", root)
            args = se.load("probe", "unit", root)
            s, epochs, scores, groups = args
            self.assertEqual(epochs["S1A"].shape, (1, 3, 3))
            self.assertTrue((scores["S1A@K3/off"]["rank"] == 1).all())
            self.assertEqual(s["n"], len(groups))
            with patch.object(se, "paired_ci", lambda ds, _: {k: np.zeros((3, 2)) for k in ds}):
                md = se.render(*args)
                for phrase in ("S1A − S1S，增益差", "S1A@K3/reverse", "S1S@K3/off", "各自选中"):
                    self.assertIn(phrase, md)
            for name in ("train.json", "dev.npz", "interventions.npz"):
                path = root/"probe/S1A/s42"/name
                original = path.read_bytes()
                path.write_bytes(original+b" ")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    se.load("probe", "unit", root)
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
