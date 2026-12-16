"""Synthetic CPU replay with actual Qwen3 SDPA calls."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_route_control as c
from attention.test_latent_util_mechanism import net,synthetic


class RouteTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.runner = c.private_replay()
        _,self.ds,_ = synthetic(4)
        self.x,self.pos,_ = self.ds[0][0]

    def test_all_calls(self):
        original = F.scaled_dot_product_attention
        model = net("V3D")
        for route,(lo,hi) in c.ROUTES.items():
            seen = []
            def inspect(*args,**kw):
                self.assertFalse(kw["is_causal"])
                self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
                self.assertTrue(torch.backends.cuda.math_sdp_enabled())
                seen.append(kw["attn_mask"].clone())
                return original(*args,**kw)
            with patch.object(F,"scaled_dot_product_attention",inspect):
                self.runner.forward(model,self.x,self.pos,route)
            self.assertEqual(len(seen),36)
            for row,p in enumerate((8,11)):
                col = torch.arange(28)
                causal = (col[:,None]>=col[None]) & (col<=p+16)
                closed = causal.clone()
                closed[p+8:,p:p+8] = False
                for layer,m in zip(c.diag.CALLS,seen,strict=True):
                    self.assertTrue(torch.equal(m[row,0],causal if lo<=layer<hi else closed))
        self.assertIs(F.scaled_dot_product_attention,original)
        self.assertIn("double",c.base.ROUTES)

    def test_detect_wrong_boundary_and_restore(self):
        original = F.scaled_dot_product_attention
        masks = dict(zip(("causal","all_out"),c.masks(self.pos,20)))
        def wrong(n,x,p,route):
            return self.runner.forward(n,x,p,"early")
        with self.assertRaisesRegex(ValueError,"SDPA route"):
            c.checked_forward(wrong,net("V41A"),self.x,self.pos,"late",masks)
        self.assertIs(F.scaled_dot_product_attention,original)

    @torch.no_grad()
    def test_controls(self):
        for arm in c.mech.ARMS:
            n = net(arm)
            data = {}
            for key in ("causal","all_out"):
                m = c.diag.blocked(key,self.pos,torch.zeros_like(self.x))
                with c.diag.monitor(n,m):
                    data[key] = n(self.x,self.pos,3,mask=m).numpy()
            ix = torch.tensor([2,0,3,1])
            ds = ([(self.x[ix],self.pos[ix],ix)],self.ds[1],self.ds[2])
            out,proof = self.runner.replay(n,ds,None,data)
            self.assertEqual(proof["checked_calls"],144)
            self.assertEqual(proof["visible_calls"]["early"],18)
            self.assertEqual(proof["visible_calls"]["late"],18)
            self.assertEqual(set(c.ROUTES),set(out))
            data["all_out"][-1,0] += 1
            with self.assertRaisesRegex(ValueError,"Full control drift"):
                self.runner.replay(n,ds,None,data)

    def test_did(self):
        i = np.arange(12)
        y = i%4
        data = dict(gold=y,ids=i,groups=i//2)
        for key,n in dict(causal=5,all_out=3,early=4,late=8,cut_early=2,cut_late=3).items():
            data[key] = np.eye(4)[(y+(i>=n))%4]
        with patch.object(c.probe,"DRAWS",250):
            s = c.analyze(dict(V3D=data,V41A=data))
        self.assertEqual(s["interaction"]["V3D"]["net"],3)
        self.assertEqual(s["interaction"]["V3D"]["delta_pp"],25.)
        self.assertTrue(all(sum(v)==12 for v in s["predictions"].values()))
        self.assertIn("+25.0000",c.render(s))
        json.dumps(s,allow_nan=False)


if __name__=="__main__":
    unittest.main()
