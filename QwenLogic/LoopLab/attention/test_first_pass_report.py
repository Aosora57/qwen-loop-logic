"""Synthetic checks for the read-only T3 report."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import first_pass_report as t


class AuditTest(unittest.TestCase):
    def setUp(self):
        z = np.random.default_rng(11).normal(size=(6, 3, 4)).astype(np.float32)
        z[2] = z[0]
        h = np.ones((6, 3, 2, 5), np.float32)
        h[0, ..., [1, 2, 4]] = 0
        h[2] = h[0]
        ids, y, groups = np.array(["a", "b", "c"]), np.array([0, 1, 2]), np.array([0, 0, 1])
        self.refs = ids, y, groups, z[0].copy(), z[1].copy()
        self.data = dict(ids=ids, gold=y, groups=groups, names=list(t.PLAN), fields=t.FIELDS, sites=t.SITES,
                         archive_logits=z[0].copy(), logits=z, hidden=h,
                         **t.rank.stack([t.rank.rank_scores(x, y) for x in z]))

    def test_value_identity(self):
        t.check_arrays(self.data, *self.refs)
        for field, ix in (("logits", (0, 0, 0)), ("logits", (1, 1, 3)), ("logits", (2, 2, 3)),
                          ("hidden", (2, 0, 0, 0)), ("archive_logits", (0, 2)), ("rank", (4, 1)),
                          ("brier", (5, 2))):
            bad = self.data[field].copy()
            bad[ix] += 1
            with self.subTest(field=field, ix=ix), self.assertRaises(ValueError):
                t.check_arrays(dict(self.data, **{field: bad}), *self.refs)

    def test_physical_cards(self):
        ids = {2:t.GPU2,3:"GPU-7b6ec12a-3f3a-ca59-5a19-97f0e8217406",
               4:"GPU-9f0d8193-4669-b45d-d421-ca204276a14d",5:"unknown"}
        for run in ("t3replay01","t201","t401","new"):
            for card, uuid in ids.items():
                env = dict(visible_devices_env=uuid)
                if card in ((3,4) if run == "new" else (2,)):
                    self.assertEqual(t.physical_card(run,env), card)
                else:
                    with self.assertRaisesRegex(ValueError,"GPU"):
                        t.physical_card(run,env)
        cells = [(None,{"B0":dict(eval_card=c)}) for c in (3,4,3)]
        grouped = t.timing_groups(cells)
        self.assertEqual([[s for s,_ in samples] for samples in grouped.values()], [[42,44],[43]])

    def test_pairs(self):
        pairs = list(t.contrasts())
        self.assertEqual(len(set(pairs)), 8)
        for name in ("first05", "first10", "first20"):
            self.assertIn((name, "euler"), pairs)
            self.assertIn((name, "B0"), pairs)
        a = np.array([[True, False, True]]*3)
        b = np.array([[False, True, True]]*3)
        # Two opposite changes in one stem must remain together in every draw.
        self.assertEqual(t.rank.report.paired_compare(a, b, self.refs[2])["ci95"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
