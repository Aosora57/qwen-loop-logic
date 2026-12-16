"""Synthetic CPU controls for shared-donor, paired-seed replay."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_repeat_swap as r


def trial(seed):
    ids = np.arange(48)
    y = ids%4
    native = np.eye(4,dtype=np.float32)[y]
    if seed==44:
        native[8] = native[1]
    scores = np.broadcast_to(native,(5,4,2,len(ids),4)).copy()
    scores[1,3,0,8] = native[0 if seed==44 else 1]
    donors = np.stack([np.roll(ids,i) for i in (0,1,4,-1)])
    return dict(ids=ids,gold=y,groups=ids//2,donors=donors,lengths=100+(ids==47),
                points=r.s.POINTS,kinds=r.s.swap.KINDS,modes=r.s.MODES,native=native,scores=scores)


class RepeatSwapTest(unittest.TestCase):
    def setUp(self):
        self.data = {seed:trial(seed) for seed in (42,43,44)}

    def test_opposite_shifts(self):
        a = r.analyze(self.data)
        json.dumps(a,allow_nan=False)
        self.assertIn("43/44",r.render(a))
        self.assertEqual(a["exact"]["n"],44)
        self.assertFalse(any(row["primary"] for row in a["exact"]["rows"]))
        primary = {tuple(row["seeds"]):row for row in a["full"]["rows"] if row["primary"]}
        self.assertEqual(tuple(primary),r.SETS)
        for row in primary.values():
            self.assertEqual((row["point"],row["kind"],row["mode"]),("after18","different","direct"))
        self.assertEqual(primary[43,]["net"],-1)
        self.assertEqual(primary[44,]["net"],1)
        self.assertEqual(primary[43,]["effect"]["gold_net"]["count"],1)
        self.assertEqual(primary[44,]["effect"]["gold_net"]["count"],-1)
        for key in ("correct","gold_net","truth_p"):
            self.assertEqual(primary[43,44]["effect"][key]["ci95_pp"],[0.,0.])
        self.assertAlmostEqual(primary[42,43,44]["net"],-1/3)
        self.assertEqual(primary[43,44]["changed"],1)

    def test_reject_alignment(self):
        for key in ("ids","donors","lengths","groups","points","gold"):
            with self.subTest(key=key):
                data = dict(self.data)
                data[44] = dict(data[44],**{key:np.flip(data[44][key])})
                with self.assertRaisesRegex(ValueError,"Seed alignment"):
                    r.analyze(data)

    def test_reject_controls(self):
        for i,j in ((1,0),(4,3)):
            self.data[43] = trial(43)
            self.data[43]["scores"][i,j,0,0,0] += 1
            with self.assertRaises(ValueError):
                r.analyze(self.data)


if __name__=="__main__":
    unittest.main()
