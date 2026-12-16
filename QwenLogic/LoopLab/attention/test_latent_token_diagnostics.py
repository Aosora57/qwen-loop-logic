"""CPU-only V3-H tests with a tiny 28-layer tied GQA model."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_token_diagnostics as d
from attention.test_decision import model
from attention.test_latent_tokens import mixed


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.net = d.lm.LatentModel(model(),"V3D",42).eval()
        self.x,self.pos = mixed()
        self.roles = torch.zeros_like(self.x)
        self.roles[:,1:3] = 1
        self.roles[:,3:4] = 2
        self.roles[:,4:8] = 3
        self.roles[torch.arange(2),self.pos[:,-1]] = 4
        self.ds = ([(self.x,self.pos,torch.arange(2))],torch.tensor([0,1]),37)

    def test_layout_and_edges(self):
        codes,q = d.layout(self.pos,self.roles)
        start = d.lm.starts(self.pos)
        base = d.blocked("causal",self.pos,self.roles)
        masks = {name:d.blocked(name,self.pos,self.roles) for name in d.MASKS}
        for i,p in enumerate(start.tolist()):
            self.assertEqual(q[i].tolist(),list(range(p,p+8))+[p+16])
            self.assertEqual(codes[i,p:p+8].tolist(),list(range(4,12)))
            self.assertFalse(base[i,:,:,p+17:].any())
            for name,m in masks.items():
                self.assertFalse((m & ~base).any())
                self.assertTrue(m.any(-1).all())
                actual = set(map(tuple,torch.nonzero(base[i,0] & ~m[i,0]).tolist()))
                if name=="causal":
                    expected = set()
                elif name=="answer":
                    expected = {(p+16,j) for j in range(p,p+8)}
                elif name in ("stem","options"):
                    keys = (1,2) if name=="stem" else range(4,8)
                    expected = {(i,j) for i in range(p,p+8) for j in keys}
                elif name=="all_out":
                    expected = {(i,j) for i in range(p+8,m.shape[-1]) for j in range(p,p+8)}
                else:
                    key = p+d.SLOTS.index(name)
                    expected = {(i,key) for i in range(key+1,m.shape[-1])}
                self.assertEqual(expected,actual,name)

    @torch.no_grad()
    def test_interventions(self):
        self.net.reasoning_tokens.add_(.02)
        before = self.net.reasoning_tokens.clone()
        with redirect_stdout(io.StringIO()):
            data = d.intervene(self.net,self.ds,[self.roles])
        self.assertTrue(torch.equal(before,self.net.reasoning_tokens))
        self.assertEqual(set(data),set(d.MASKS+d.VECTORS))
        np.testing.assert_allclose(data["native"],data["causal"],atol=2e-6)
        self.assertFalse(np.array_equal(data["native"],data["initial"]))
        self.assertFalse(np.array_equal(data["causal"],data["R1"]))
        s = d.intervention_stats(dict(data,gold=np.arange(2),groups=np.arange(2)))
        self.assertEqual(s["R8"]["control"],"causal")
        self.assertEqual(s["shuffle"]["control"],"native")
        self.assertIn("MATH","".join(d.intervention_text(s)))
        json.dumps(s,allow_nan=False)

    @torch.no_grad()
    def test_native_trace_and_grouping(self):
        expected = self.net(self.x,self.pos,3)
        obs = d.observe(self.net,self.ds,[self.roles])
        np.testing.assert_array_equal(obs["native"],expected.numpy())
        self.assertEqual(obs["sample"].tolist(),[0])
        self.assertEqual(obs["mass"].shape,(1,36,4,9,12))
        self.assertLess(obs["error"][:,:,2].max(),2e-6)
        np.testing.assert_allclose(obs["mass"].sum(-1),1.,atol=1e-6)
        self.assertEqual(np.triu(obs["mass"][...,:8,4:],1).max(),0)
        np.testing.assert_array_equal(obs["states"][0,0],self.net.reasoning_tokens.numpy())
        s = d.observation_stats(dict(obs,gold=np.arange(2),role_counts=np.ones((2,4))))
        self.assertEqual(len(s["groups"]["all"]["calls"]),36)
        self.assertEqual(s["groups"]["all"]["n"],1)
        self.assertIn("step3","".join(d.observation_text(s)))
        json.dumps(s,allow_nan=False)

    def test_restores_on_failure(self):
        original = F.scaled_dot_product_attention
        with self.assertRaisesRegex(ValueError,"SDPA mode"):
            with d.monitor(self.net,d.blocked("answer",self.pos,self.roles)):
                self.net(self.x,self.pos,3)
        self.assertIs(original,F.scaled_dot_product_attention)
        self.assertFalse(self.net.base.model.layers[0].self_attn._forward_pre_hooks)

    def test_diversity(self):
        h = np.stack([np.eye(8),-np.eye(8)])
        s = d.diversity(h,-h)
        self.assertAlmostEqual(s["effective_rank"],8)
        self.assertEqual(s["input_variance_fraction"],[1.]*8)
        self.assertEqual(s["relative_update"],[2.]*8)
        repeated = d.diversity(np.ones_like(h))
        self.assertAlmostEqual(repeated["effective_rank"],1,places=5)
        self.assertAlmostEqual(repeated["mean_cosine"],1)
        self.assertEqual(repeated["input_variance"],[0.]*8)


if __name__=="__main__":
    unittest.main()
