"""CPU tests for V4-0B pair selection, stage boundaries and effects."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_swap as s
from attention.test_latent_tokens import mixed
from attention.test_decision import model
from verify_decision import intervals


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_donors(self):
        n = 32
        groups = np.arange(n)//2
        lengths = np.arange(n)%7+90
        y = np.arange(n)%4
        d = s.pairs(lengths,groups,y)
        np.testing.assert_array_equal(d[0],np.arange(n))
        np.testing.assert_array_equal(d,s.pairs(lengths,groups,y))
        np.testing.assert_array_equal(d[1],s.pairs(lengths,groups,y[::-1])[1])
        for j in (1,2,3):
            for i,donor in enumerate(d[j]):
                allowed = groups!=groups[i]
                if j==2:
                    allowed &= y==y[i]
                if j==3:
                    allowed &= y!=y[i]
                self.assertTrue(allowed[donor])
                self.assertEqual(abs(lengths[i]-lengths[donor]),abs(lengths[i]-lengths[allowed]).min())

    def test_transform(self):
        _,pos = mixed()
        h = torch.randn(2,28,16)
        loc = s.locations(pos)
        donor = h[loc].flip(0)
        matched = s.replace(h,loc,donor,"norm")
        torch.testing.assert_close(matched[loc].norm(dim=2),h[loc].norm(dim=2))
        torch.testing.assert_close(s.replace(h,loc,donor,"mean")[loc],donor.mean(1,keepdim=True).expand_as(donor))
        direct = s.replace(h,loc,donor,"direct")
        keep = torch.ones(2,28,dtype=torch.bool)
        keep[loc] = False
        self.assertTrue(torch.equal(h[keep],direct[keep]))
        self.assertTrue(torch.equal(direct[loc],donor))
        self.assertEqual(loc[1][:,0].tolist(),[8,11])

    @torch.no_grad()
    def test_cached_against_in_place_full_forward(self):
        net = s.lm.LatentModel(model().bfloat16(),"V3D",42).eval()
        x,pos = mixed()
        native,states = s.trace(net,x,pos)
        loc = s.locations(pos)
        # The batch is intentionally not in corpus order.
        ref = native.flip(0).numpy()
        pairs = np.array([[0,1],[1,0],[1,0],[1,0]])
        z = s.replay(net,[(x,pos,torch.tensor([1,0]))],pairs,ref)
        for i,point in enumerate(s.POINTS):
            donor = states[point][loc].flip(0)
            def apply(event,step,h):
                name = ("step"+str(step) if event=="step" else
                        {"embed":"input","prefix":"prefix","suffix":"after27"}[event])
                if name==point:
                    h[loc] = donor
            def before(module,args):
                if point=="before27":
                    args[0][loc] = donor
            hook = net.base.model.layers[27].register_forward_pre_hook(before)
            try:
                actual = net(x,pos,3,observer=apply)
            finally:
                hook.remove()
            np.testing.assert_array_equal(actual.flip(0).numpy(),z[i,1,0])
        self.assertFalse(np.array_equal(z[1,1,0],ref))
        self.assertFalse(np.array_equal(z[0,1,1],ref))
        z[0,1,1,0,0] += 10
        with self.assertRaisesRegex(ValueError,"donor mean"):
            s.controls(z,ref)

    def test_bootstrap_and_direction(self):
        g = np.array([1,1,2,3,4,7])
        net = np.array([1,1,1,-1,0,-1])
        ci = s.bootstrap(g,[net,net*0])
        np.testing.assert_allclose(ci[0]*100,intervals(net[None],g)[0],atol=.000051)
        np.testing.assert_array_equal(ci[1],[0.,0.])
        a = np.eye(4)[[0,1,1,3,1,0]]
        b = np.eye(4)[[1,1,0,3,1,1]]
        y = np.zeros(6,dtype=int)
        d = s.shifts(b,a,y,1-y)
        self.assertEqual(d["donor"]["toward"],2)
        self.assertEqual(d["donor"]["away"],1)
        self.assertGreater(d["donor"]["delta"],0)
        self.assertGreater(d["kl"],0)
        self.assertEqual(d["changed"],3)
        self.assertEqual(s.compare(b.argmax(1)==y,a.argmax(1)==y)["wrong_both"],3)

    def test_report_controls(self):
        y = np.arange(8)%4
        native = np.eye(4,dtype=np.float32)[(y+1)%4]
        z = np.broadcast_to(native,(6,4,3,8,4)).copy()
        z[0,:,1] = np.eye(4)[y]
        s.controls(z,native)
        lengths,groups = np.arange(8)+100,np.arange(8)
        a = np.repeat(native[:,None],3,axis=1)
        r = s.analyze(dict(scores=z,gold=y,groups=groups,lengths=lengths,
                           donors=s.pairs(lengths,groups,y),v3d=a,t1c=a))
        self.assertEqual(len(r["rows"]),72)
        row = r["rows"][10]
        self.assertEqual(row["vs_native"]["net"],8)
        self.assertEqual(row["vs_self_mean"]["net"],0)
        self.assertEqual(row["mean_effect"]["donor"]["ci95"],[0,0])
        json.dumps(r,allow_nan=False)


if __name__=="__main__":
    unittest.main()
