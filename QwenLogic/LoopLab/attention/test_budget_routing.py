"""Synthetic tests for U5. No GPU, local checkpoint or timing records required."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_routing as b


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.groups = np.repeat(np.arange(80),2)
        self.fold = b.split_groups(self.groups)
        rng = np.random.default_rng(9)
        self.y = rng.integers(0,4,len(self.groups))
        self.z = rng.normal(size=(len(self.groups),3,4)).astype(np.float32)
        self.lengths = rng.integers(10,100,len(self.y))

    def test_features(self):
        x = b.features(np.array([[0,0,0,0],[2000,1000,0,-1]]),[2,3])
        np.testing.assert_allclose(x,[[.25,np.log(4),0,2],[1.,0.,1000.,3]])
        params = b.fit(np.ones_like(self.z[:,0],dtype=float),np.ones(len(self.y)),self.fold)
        self.assertTrue(np.isfinite(params).all())

    def test_quotas_and_order(self):
        select = b.select(np.ones(len(self.y)),self.fold)
        self.assertEqual(select.sum(),16)
        np.testing.assert_array_equal(b.quotas(self.fold),[4,3,3,3,3])
        for f,q in enumerate(b.quotas(self.fold)):
            ix = np.flatnonzero(self.fold == f)
            np.testing.assert_array_equal(select[ix],np.arange(len(ix))<q)
        self.assertEqual(sum(row["stems"] for row in b.fold_audit(self.groups,self.fold)),80)
        bad = self.fold.copy()
        bad[0] = (bad[0]+1)%5
        with self.assertRaisesRegex(ValueError,"leakage"):
            b.fold_audit(self.groups,bad)

    def test_no_same_fold_labels_or_deep_features(self):
        ref = b.route(self.z,self.y,self.lengths,self.fold,42)
        for f in range(5):
            test = self.fold == f
            y,z = self.y.copy(),self.z.copy()
            y[test] = (y[test]+1)%4
            z[test,1:] *= -1
            alt = b.route(z,y,self.lengths,self.fold,42)
            np.testing.assert_array_equal(ref["params"][f],alt["params"][f])
            for k in ("ridge","gap","random","score"):
                np.testing.assert_array_equal(ref[k][test],alt[k][test])
            z[test,0] *= 2
            third = b.route(z,y,self.lengths,self.fold,42)
            np.testing.assert_array_equal(ref["params"][f],third["params"][f])

    def test_replay(self):
        class Tiny(torch.nn.Module):
            def forward(self, tokens, pos, k):
                return tokens[:, :4].float()+k
        x = np.tile(np.arange(100),(len(self.y),1))+np.arange(len(self.y))[:,None]
        pos = self.lengths[:,None]-1
        inputs = dict(tokens=x,pos=pos,fold=self.fold)
        z = np.stack([x[:,:4]+k for k in (1,2,3)],axis=1).astype(np.float32)
        plans = b.route(z,self.y,self.lengths,self.fold,42)
        results, actual = b.measure(Tiny(),torch.device("cpu"),inputs,plans["params"],plans["ridge"])
        self.assertEqual(len(results["ridge"]),4)
        self.assertEqual(b.verify_replay(actual,z,plans["ridge"])["logit_rows"],0)
        self.assertEqual(b.cost("ridge",self.lengths,plans["ridge"])["mean_depth"],31.6)
        actual["ridge"][plans["ridge"],0] += 9
        self.assertEqual(b.verify_replay(actual,z,plans["ridge"])["changed_answers"],16)
        actual["ridge"][~plans["ridge"],0] += 1
        with self.assertRaisesRegex(ValueError,"full-batch"):
            b.verify_replay(actual,z,plans["ridge"])


if __name__ == "__main__":
    unittest.main()
