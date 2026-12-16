"""Synthetic CPU checks. Never open real experiment artifacts."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_aux_swap as aux
from attention.test_decision import model
from attention.test_latent_tokens import mixed


class AuxiliarySwapTest(unittest.TestCase):
    def test_matched_direction(self):
        n = 48
        y = np.arange(n)%4
        lengths = np.full(n,111)
        lengths[-1] = 140
        d = np.array([np.roll(np.arange(n),j) for j in (0,1,4,-1)])
        old = np.eye(4,dtype=np.float32)[y]
        new = old.copy()
        new[9] = old[8]
        a = np.broadcast_to(old,(6,4,3,n,4)).copy()
        b = np.broadcast_to(new,a.shape).copy()
        b[2,3,0,[0,8]] = old[1]
        data = dict(donors=d,groups=np.arange(n),lengths=lengths,gold=y,
                    v3d=np.repeat(old[:,None],3,axis=1),scores=a)
        result = aux.analyze(data,new,b)
        def row(name):
            return next(v for v in result[name]["rows"] if v["point"]=="step2" and
                        v["kind"]=="different" and v["mode"]=="direct")
        self.assertEqual(result["exact"]["n"],44)
        self.assertEqual(row("full")["paired"]["flip"]["net"],2)
        self.assertEqual(row("exact")["paired"]["flip"]["net"],1)
        self.assertEqual(row("exact")["paired"]["gold_in"]["net"],1)
        self.assertEqual(row("exact")["paired"]["pred_out"]["net"],1)
        self.assertEqual(row("exact")["paired"]["correct"]["net"],-1)
        self.assertEqual(row("exact_agree")["paired"]["flip"]["net"],0)
        self.assertIn("供体真值",aux.render(result))
        json.dumps(result,allow_nan=False)

    @torch.no_grad()
    def test_v41a_cached_replay_without_classifier(self):
        torch.set_num_threads(1)
        net = aux.train.UtilModel(model().bfloat16(),"V41A",42).eval().requires_grad_(False)
        x,pos = mixed()
        def reject(module,args):
            self.fail("Auxiliary classifier was invoked")
        hook = net.classifier.register_forward_pre_hook(reject)
        try:
            ref = net(x,pos,3).numpy()
            d = np.array([[0,1],[1,0],[1,0],[1,0]])
            z = aux.swap.replay(net,[(x,pos,torch.arange(2))],d,ref)
            self.assertEqual(z.shape,(6,4,3,2,4))
            loc = aux.swap.locations(pos)
            def replace(event,step,h):
                if event=="step" and step==3:
                    h[loc] = h[loc].flip(0)
            np.testing.assert_array_equal(net(x,pos,3,observer=replace).numpy(),z[3,3,0])
        finally:
            hook.remove()


if __name__=="__main__":
    unittest.main()
