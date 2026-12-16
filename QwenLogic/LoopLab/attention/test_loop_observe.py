"""Small random CPU models only."""
import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import loop_observe as o
from attention.test_decision import model,dataset


class ObserveTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ds = dataset()
        self.roles = [torch.tensor([[1,2,3,3,3,3,4],[1,0,3,3,3,4,0]])]*2

    def test_visits_and_drift(self):
        sample = np.array([0,1,3])
        for arm,n in zip(o.MODELS,[28,48,32,36]):
            with self.subTest(arm=arm):
                net = o.model(model(),arm)
                k = o.MODELS[arm][1]
                original = o.dt.predict(net,self.ds,k)[0].numpy()
                z,a,b,h = o.observe(net,arm,self.ds,self.roles,sample,original)
                np.testing.assert_array_equal(z,original[sample])
                self.assertEqual(a.shape,(3,n,4,len(o.LAYER_FIELDS)))
                self.assertEqual(h.shape,(3,28,4,32))
                self.assertEqual(b.shape,(3,k,4,len(o.WINDOW_FIELDS)))
                self.assertGreater(a[:,:,0,5].min(),0.)
                self.assertGreater(a[:,:,0,6].min(),0.)
                if arm=="B0":
                    self.assertFalse(b[:,:,:,7].any())
                else:
                    self.assertGreater(b[:,0,0,7].min(),0.)
                self.assertFalse(any(layer._forward_hooks for layer in net.base.model.layers))

    def test_cka_and_pooling(self):
        x = np.random.default_rng(123).normal(size=(5,28,4,8))
        y = 2*x+1
        counts = np.ones((5,4),int)
        counts[0,1] = 0
        result = o.align({"x":x,"y":y},counts)
        self.assertEqual(len(result),112)
        self.assertEqual(result[1]["n"],4)
        np.testing.assert_allclose([r["linear_cka"] for r in result],1.)
        r = o.Reduction(self.roles[0],2)
        values = torch.ones((2,7,2))
        values[1,-1] = 900.
        self.assertEqual(r.pool(values)[1,3,0].item(),1.)
        self.assertEqual(r.pool(values)[1,1,0].item(),0.)

    def test_reject_unmatched_scores(self):
        net = o.model(model(),"B0")
        with self.assertRaisesRegex(ValueError,"logits"):
            o.observe(net,"B0",self.ds,self.roles,np.arange(0,4,2),np.zeros((4,4)))


if __name__=="__main__":
    unittest.main()
