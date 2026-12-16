"""Synthetic CPU tests. Never open real checkpoints or run device discovery."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_bottleneck_replay as b
from attention.test_latent_tokens import mixed
from attention.test_latent_util_mechanism import net


class BottleneckTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.x,self.pos = mixed()
        self.roles = torch.zeros_like(self.x)
        self.roles[:,1:3] = 1
        self.roles[:,3] = 2
        self.roles[:,4:8] = 3
        self.model = net("V3D")

    def test_edges(self):
        masks = b.masks(self.pos,20)
        for row,start in enumerate((8,11)):
            for i in range(28):
                for j in range(28):
                    causal = j<=i and j<=start+16
                    self.assertEqual(bool(masks[0][row,0,i,j]),causal and (i<start+8 or j>=start))
                    self.assertEqual(bool(masks[1][row,0,i,j]),causal and (i<start+8 or j>=start+8))

    def test_all_real_calls_and_rotary(self):
        original = F.scaled_dot_product_attention
        masks = b.masks(self.pos,20)
        for route,(lo,hi) in b.ROUTES.items():
            seen,position = [],[]
            def inspect(*args,**kw):
                self.assertFalse(kw["is_causal"])
                self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
                self.assertTrue(torch.backends.cuda.math_sdp_enabled())
                seen.append(kw["attn_mask"].clone())
                return original(*args,**kw)
            def inspect_pos(module,args,kwargs):
                position.append(kwargs["position_ids"])
            hook = self.model.base.model.rotary_emb.register_forward_pre_hook(inspect_pos,with_kwargs=True)
            try:
                with patch.object(F,"scaled_dot_product_attention",inspect):
                    b.forward(self.model,self.x,self.pos,route)
            finally:
                hook.remove()
            self.assertEqual(len(seen),36)
            self.assertEqual(len(position),1)
            torch.testing.assert_close(position[0],torch.arange(28)[None])
            for layer,mask in zip(b.diag.CALLS,seen,strict=True):
                self.assertTrue(torch.equal(mask,masks[0 if lo<=layer<hi else 1]),(route,layer))
            self.assertIs(F.scaled_dot_product_attention,original)

    def test_perturbation_path_and_padding(self):
        x,p = self.x,self.pos
        for arm in b.mech.ARMS:
            model = net(arm)
            proof = b.witness(model,x,p,self.roles)
            self.assertEqual(proof["double"]["changed_suffix_calls"],[])
            self.assertGreater(proof["strict"]["changed_scores"],0)
            for route in b.ROUTES:
                z,h = b.forward(model,x,p,route,capture=True)
                padded = x.clone()
                padded[0,17:] = 13
                other = b.forward(model,padded,p,route,capture=True)
                self.assertTrue(torch.equal(h,other[1]))
                self.assertTrue(torch.equal(z,other[0]))
                solo = b.forward(model,x[:1,:17],p[:1],route)[0]
                torch.testing.assert_close(z[:1],solo,rtol=.02,atol=.004)
                # Changed future suffix values cannot reach an earlier query.
                future = x.clone()
                future[torch.arange(2),p[:,-1]] = 13
                _,late = b.forward(model,future,p,route,capture=True)
                self.assertTrue(torch.equal(h[:,:,:-1],late[:,:,:-1]))
                self.assertFalse(torch.equal(h[:,:,-1],late[:,:,-1]))
            zero = torch.zeros_like(model.reasoning_tokens)
            plain = b.forward(model,x,p,"double")[0]
            self.assertTrue(torch.equal(plain,b.forward(model,x,p,"double",tokens=zero)[0]))
            self.assertFalse(torch.equal(b.forward(model,x,p,"strict")[0],
                                         b.forward(model,x,p,"strict",tokens=zero)[0]))

    @torch.no_grad()
    def test_control_replay_and_report(self):
        samples,metadata = {},{}
        for arm in b.mech.ARMS:
            model = net(arm)
            data = dict(gold=np.arange(2),ids=np.arange(2),groups=np.arange(2))
            for key in b.CONTROLS:
                mask = None if key=="native" else b.diag.blocked(key,self.pos,self.roles)
                with b.diag.monitor(model,mask):
                    data[key] = model(self.x,self.pos,3,mask=mask).numpy()
            ds = ([(self.x,self.pos,torch.arange(2))],torch.tensor([0,1]),37)
            samples[arm],proof = b.replay(model,ds,self.roles,data)
            metadata[arm] = dict(proof=proof,card=dict(physical_index=5),seconds=1,peak_gib=1)
        result = b.analyze(samples)
        self.assertIn("strict-double",result["interaction"])
        self.assertEqual(len(result["metrics"]),16)
        self.assertIn("不能替代匹配训练",b.render(dict(result,metadata=metadata)))
        json.dumps(result,allow_nan=False)
        data["all_out"][0,0] += 1
        with self.assertRaisesRegex(ValueError,"Historical control"):
            b.replay(model,ds,self.roles,data)


if __name__=="__main__":
    unittest.main()
