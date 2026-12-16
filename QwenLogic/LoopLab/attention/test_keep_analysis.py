"""CPU-only S4 post-hoc tests on synthetic fixtures."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import keep_analysis as ka
from test_transfer_report import prepare, fixture


def scores(states, confidence):
    s = np.array(states)
    return {1: dict(rank=2-s//2, confidence=np.array(confidence)), 3: dict(rank=2-s%2)}


class KeepTests(unittest.TestCase):
    def test_transition_accounting(self):
        a = np.array([1,1,1,2,2,2,0,3])
        b = np.array([1,3,0,2,3,0,1,1])
        matrix, stats = ka.transition(a, b)
        self.assertEqual(stats, [1,2,2,1,2,0,-1,1,2])
        self.assertEqual(matrix[1].tolist(), [1,1,0,1])
        self.assertEqual(matrix[2].tolist(), [1,0,1,1])
        self.assertEqual(matrix.sum(), 8)

    def test_intersections_and_rates(self):
        data = dict(J=scores([2,3,0,1], [.8,.8,.7,.9]),
                    A=scores([3,3,1,1], [.8,.79,.7,.9]),
                    B=scores([3,0,2,1], [.79,.9,.7,.9]))
        j, a = ka.state(data["J"]), ka.state(data["A"])
        groups = np.array([4,4,8,11])
        hi, yes, no = ka.cohorts(data, ["J","A"])
        self.assertEqual(ka.conditional(j,a,groups,*hi[1:]), [1,1,0,1,"100.000","0.000","-100.000",[-100,-100]])
        self.assertEqual(ka.conditional(j,a,groups,*yes[1:])[-2:], ["-50.000",[-50,-50]])
        self.assertEqual(ka.conditional(j,a,groups,*no[1:])[-2:], ["+50.000",[0,100]])
        hi, yes, no = ka.cohorts(data, data)
        self.assertEqual(ka.conditional(j,a,groups,*hi[1:])[-1], "—")
        self.assertEqual([m[1].sum() for m in (hi, yes, no)], [0,1,1])

    def test_direct_pairing(self):
        groups = np.array([1,1,4,4])
        d = {1: np.array([[1,1,0,0],[-1,-1,0,0]]), 3: np.array([[1,1,1,1],[0,0,0,0]])}
        one, three, net = ka.direct(d, groups)
        self.assertEqual(one, ("K1", [2,-2], 0., [0.,0.]))
        self.assertEqual(three, ("K3", [4,0], 50., [50.,50.]))
        self.assertEqual(net, ("净纠错", [2,2], 50., [50.,50.]))

    def test_replication_excludes_screening_seed(self):
        hits, history = {}, {}
        for i in (42,43,44):
            hits[i] = {a: {1: np.zeros(2, int), 3: np.full(2, int(a == "S4A" and i == 42))}
                       for a in ka.TRIO}
            history[i] = {a: [dict(epoch=n, dev=dict(correct=n,nll=.4,brier=.5)) for n in (1,2,3)]
                          for a in ka.TRIO}
        md = ka.trio_report(hits, history, np.array([1,3]))
        self.assertIn("|复验|[43, 44]|S4A − S4U|K3|[0, 0]|+0.0000|[0.0, 0.0]|", md)
        self.assertIn("|筛选|[42]|S4A − S4U|净纠错|[2]|+100.0000|[100.0, 100.0]|", md)
        self.assertIn("|43|S4J|3|3|0.400000|0.500000|", md)
        with self.assertRaisesRegex(ValueError, "arms"):
            ka.build("unit", [42], arms=["S4J","S4A","S4A"])

    @patch.object(ka.tr.verify, "validate_inputs")
    def test_verified_files(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, "E0", 42)
            for a in ka.ARMS:
                prepare(root, a)
            text = ka.build("unit", [42], root)
            self.assertIn("五组共同题集", text)
            self.assertIn("全量 dev · 1562 题", text)
            self.assertIn("丢掉改错", text)
            self.assertNotIn("三组直接配对", text)
            trio = ka.build("unit", [42], root, arms=ka.TRIO)
            self.assertIn("三组共同题集", trio)
            self.assertIn("S4A − S4U", trio)
            self.assertNotIn("S4C", trio)
            (root/"unit/S4C/s42/dev.npz").write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError, "S4C s42.*dev_sha256"):
                ka.build("unit", [42], root)


if __name__ == "__main__":
    unittest.main()
