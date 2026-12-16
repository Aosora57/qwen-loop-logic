"""Check the U5 post hoc score, tie breaking and replay on CPU only."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gap_timing as g


class GapTest(unittest.TestCase):
    def test_gap_only(self):
        rng = np.random.default_rng(12)
        folds = np.arange(100)%5
        x = rng.normal(size=(100,4))
        np.testing.assert_array_equal(g.b.score(x, folds, g.gap_params()), -x[:,2])

    def test_replay(self):
        class Model(torch.nn.Module):
            def forward(self, tokens, pos, k):
                return tokens[:,:4].float()*k

        x = np.zeros((100,16),dtype=int)
        x[:,0] = np.arange(100)%3
        inputs = dict(tokens=x, pos=np.full((100,1),15), fold=np.arange(100)%5, ids=np.arange(100))
        take = g.b.select(-x[:,0],inputs["fold"])
        np.testing.assert_array_equal(np.flatnonzero(take),np.arange(0,30,3))
        samples, z = g.measure(Model(), torch.device("cpu"), inputs, take)
        self.assertEqual(list(samples), ["K1","K2","K3","gap"])
        self.assertEqual(len(samples["gap"]),4)
        archived = np.stack([x[:,:4]*k for k in range(1,4)],axis=1)
        z["gap"][0,1] = 1.
        m = g.assess(z,archived,np.zeros(len(x),dtype=int),inputs,take)
        self.assertEqual(m["vs_offline"]["spoiled"],1)
        self.assertEqual(m["changes"][0]["id"],"0")
        with self.assertRaisesRegex(ValueError,"gap mask"):
            g.assess(z,archived,np.zeros(len(x),dtype=int),inputs,~take)


if __name__ == "__main__":
    unittest.main()
