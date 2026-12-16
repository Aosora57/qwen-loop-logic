"""CPU V42B read-path tests with a tiny tied model."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_last_route as r
from attention.test_latent_tokens import mixed
from attention.test_decision import model


class LastRouteTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.x,self.pos = mixed()
        self.net = r.dispatch.train.UtilModel(model().bfloat16(),"V42B",42).eval().requires_grad_(False)
        self.roles = torch.zeros_like(self.x)
        self.roles[:,1:8] = 1

    def test_sdpa_edges(self):
        original = F.scaled_dot_product_attention
        base = r.diag.lm.causal_mask(self.pos,20,8)
        for name in r.ROUTES[1:]:
            seen = []
            def inspect(*args,**kwargs):
                self.assertFalse(kwargs["is_causal"])
                self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
                seen.append(kwargs["attn_mask"].clone())
                return original(*args,**kwargs)
            with patch.object(F,"scaled_dot_product_attention",inspect):
                r.forward(self.net,self.x,self.pos,name)
            for mask,i in zip(seen,r.diag.CALLS,strict=True):
                want = base.clone()
                for b,p in enumerate((8,11)):
                    if name in ("self_only","no_text"):
                        want[b,0,p+7,:p] = False
                    if name in ("self_only","no_peers") or name=="drop_early" and i<10 or name=="drop_late" and i>=10:
                        want[b,0,p+7,p:p+7] = False
                self.assertTrue(torch.equal(mask,want),(name,i))

    def test_suffix_is_future(self):
        x,p = self.x,self.pos
        future = x.clone()
        future[0,8:] = 13
        future[1,11:] = 13
        for route in r.ROUTES:
            z,h = r.forward(self.net,x,p,route,True)
            v,t = r.forward(self.net,future,p,route,True)
            self.assertTrue(torch.equal(z,v) and torch.equal(h,t))

    @torch.no_grad()
    def test_replay(self):
        x,p = self.x,self.pos
        ds = ([(x,p,torch.arange(2))],torch.tensor([1,2]),37)
        expected = self.net(x,p,3).numpy()
        a,w = r.replay(self.net,ds,self.roles,expected)
        self.assertEqual(w["self_only"]["changed_calls"],[])
        self.assertGreater(w["no_text"]["changed_scores"],0)
        self.assertTrue(w["no_peers_zero_exact"])
        np.testing.assert_array_equal(a["native"],expected)
        result = r.analyze(dict(a,gold=np.array([1,2]),groups=np.arange(2)))
        self.assertEqual(sum(result["counts"]["self_only"]),2)
        result["metadata"] = dict(proof=w,card=dict(physical_index=7))
        self.assertIn("drop_early",r.render(result))


if __name__=="__main__":
    unittest.main()
