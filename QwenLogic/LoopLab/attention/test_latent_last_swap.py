"""CPU-only replay equivalence and paired diagnostics."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_last_swap as s
from attention.test_latent_tokens import mixed
from attention.test_decision import model


class LastSwapTest(unittest.TestCase):
    def test_replay(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        net = s.dispatch.train.UtilModel(model().bfloat16(),"V42B",42).eval().requires_grad_(False)
        x,pos = mixed()
        loc = s.locations(pos)
        ix = torch.tensor([1,0])
        native = net(x,pos,3)[ix].numpy()
        donors = np.array([[0,1],[1,0],[1,0],[1,0]])
        scores = s.replay(net,[(x,pos,ix)],donors,native)
        for i,point in enumerate(s.POINTS):
            def exchange(h):
                h[loc] = h[loc].flip(0)
            if point=="step3":
                def observe(event,step,h):
                    if event=="step" and step==3:
                        exchange(h)
                want = net(x,pos,3,observer=observe)
            else:
                layer = net.base.model.layers[int(point[5:])]
                hook = layer.register_forward_hook(lambda m,a,h:exchange(h))
                try:
                    want = net(x,pos,3)
                finally:
                    hook.remove()
            np.testing.assert_array_equal(want[ix].numpy(),scores[i,3,0])
        self.assertTrue((scores[0,3,0]!=native).any())
        for i,j in ((0,0),(-1,3)):
            bad = scores.copy()
            bad[i,j,1,0,0] += 1
            with self.assertRaises(ValueError):
                s.controls(bad,native)

    def test_positions(self):
        x,pos = mixed()
        h = torch.randn(len(x),x.shape[1]+8,16)
        loc = s.locations(pos)
        other = s.swap.replace(h,loc,h[loc].flip(0),"norm")
        changed = (h!=other).any(-1)
        self.assertEqual(changed[0].nonzero().flatten().tolist(),list(range(8,15)))
        self.assertEqual(changed[1].nonzero().flatten().tolist(),list(range(11,18)))
        torch.testing.assert_close(other[loc].norm(dim=-1),h[loc].norm(dim=-1))

    def test_statistics(self):
        ids = np.arange(48)
        y = ids%4
        native = np.eye(4,dtype=np.float32)[y]
        native[9] = native[0]
        z = np.broadcast_to(native,(5,4,2,len(ids),4)).copy()
        z[0,3,0,8] = native[1]
        d = np.stack([np.roll(ids,i) for i in (0,1,4,-1)])
        result = s.analyze(dict(gold=y,native=native,scores=z,groups=ids//2,donors=d,lengths=100+(ids==47)))
        json.dumps(result,allow_nan=False)
        self.assertIn("异标签",s.render(result))
        self.assertEqual(result["exact"]["n"],44)
        row = result["full"]["rows"][6]
        self.assertEqual(row["donor"]["net"],1)
        self.assertEqual(row["donor_pred"]["net"],-1)
        self.assertEqual(row["spoiled"],1)
        self.assertGreater(row["donor"]["delta"],0)
        self.assertLess(row["truth"]["delta"],0)
        self.assertEqual(row["ci95_pp"]["gold_net"][0],0)


if __name__=="__main__":
    unittest.main()
