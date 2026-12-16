"""Synthetic T0 checks. All writes go to a temporary directory."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_audit as t


def fixture():
    codes = np.arange(8)
    shape = (len(t.ARMS), len(t.SEEDS), len(codes), 4)
    low, deep = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for z, bit in ((low, 2), (deep, 1)):
        z[..., 0] = (codes & bit) > 0
        z[..., 1] = .5
        z[0, ..., 0] = (codes & 4) > 0
    data = dict(ids=np.array([f"q{i}" for i in codes]), groups=codes//2, gold=np.zeros(8, np.int64),
                arms=np.array(t.ARMS), seeds=np.array(t.SEEDS), low=low, deep=deep)
    return data, dict(resources={})


class AuditTest(unittest.TestCase):
    def test_decomposition_and_bounds(self):
        bits = np.repeat(np.arange(8), [3, 8, 2, 6, 2, 9, 4, 7])
        b, l, d = (bits & 4) > 0, (bits & 2) > 0, (bits & 1) > 0
        np.testing.assert_array_equal(t.combination(b, l, d), bits)
        m = t.decompose(bits)
        self.assertEqual([m[k] for k in ("net_recovery", "net_new", "added", "lost")], [5, 6, 14, 6])
        self.assertEqual(m["deep_minus_low"], 11)
        self.assertEqual(m["deep_minus_b0"], 8)
        o = t.upper_bounds(b, l, d)
        self.assertAlmostEqual(o["all_pct"], 100*(len(bits)-3)/len(bits))
        self.assertEqual([o["b0_only"], o["low_only"], o["deep_only"]], [2, 2, 8])

    def test_export(self):
        with TemporaryDirectory() as tmp, patch.object(t, "ROOT", Path(tmp)), patch.object(t, "load", fixture):
            (Path(tmp)/"demo/logs").mkdir(parents=True)
            out = t.build("demo")
            s = t.verify.read(out/"summary.json")
            self.assertEqual(s["scores_sha256"], t.digest(out/"scores.npz"))
            self.assertEqual(s["decomposition"]["S6H"]["all"]["counts"], dict.fromkeys(t.BITS, 3))
            self.assertEqual(s["comparisons"]["E0"]["42"]["deep-B0"]["fixed"], 2)
            self.assertEqual(s["stability"]["S4J"]["deep-low"]["fixed_seed_counts"][3], 2)
            with np.load(out/"scores.npz", allow_pickle=False) as f:
                for k, v in fixture()[0].items():
                    np.testing.assert_array_equal(f[k], v)
            with (out/"predictions.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9*3*8)
            self.assertEqual([r["BLD"] for r in rows[24:32]], list(t.BITS))
            with self.assertRaises(FileExistsError):
                t.build("demo")

    def test_alignment_and_digest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"dev.npz"
            d, _ = fixture()
            z = np.stack([d["low"][-1, 0], d["deep"][-1, 0]], axis=1)
            np.savez(path, ids=d["ids"], gold=d["gold"], logits=z)
            h = {"dev.npz": t.digest(path)}
            np.testing.assert_array_equal(t.raw(path, h, d["ids"], d["gold"], "S6M")[1], z[:, 1])
            with self.assertRaisesRegex(ValueError, "alignment"):
                t.raw(path, h, d["ids"][::-1], d["gold"], "S6M")
            with self.assertRaisesRegex(ValueError, "logits"):
                t.raw(path, h, d["ids"], d["gold"], "S4U")
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                t.raw(path, h, d["ids"], d["gold"], "S6M")


if __name__ == "__main__":
    unittest.main()
