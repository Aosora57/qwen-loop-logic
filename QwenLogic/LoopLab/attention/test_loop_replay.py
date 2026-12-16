"""Synthetic CPU-only tests for the U2/U3/U4 independent forward paths."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import loop_replay as r
from attention.test_decision import dataset,model,CPU


class ReplayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = r.Replay(model()).eval()
        self.x,self.pos,_ = dataset(1)[0][0]
        self.codes = torch.tensor([[1,2,3,3,3,3,4],[1,2,3,3,3,4,0]])

    def test_mac_and_roles(self):
        cfg = SimpleNamespace(hidden_size=1024,intermediate_size=3072,num_attention_heads=16,
                              num_key_value_heads=8,head_dim=128)
        basis = r.cost_basis(cfg,[(4,200)])
        self.assertEqual(basis["causal_pairs"],4*20100)
        self.assertEqual(set(r.plan("split",basis)),{"K1","K2","K3","attn1","attn3","attn6","ffn1","ffn3","ffn4"})
        offsets = [(i,i+1) for i in range(19)]
        roles = r.char_roles(dict(text="ab",question="xy"),[4,7,9,11,13,15],offsets)
        self.assertEqual(roles.tolist(),[0,0,1,1,0,2,2,0,3,0,3,0,3,0,3,0,0,0,4])

    @torch.no_grad()
    def test_skip_does_not_renormalize(self):
        vals = [self.net(self.x,self.pos,s)[1] for s in (dict(k=3,skip=2),dict(k=3,skip=3),dict(k=2))]
        self.assertTrue(torch.equal(vals[0],vals[1]))
        self.assertFalse(torch.equal(vals[1],vals[2]))
        h,pe,pos = self.net.prefix(self.x)
        q = self.net.segment(h,6,10,pe,pos)
        h = torch.lerp(h,q,1/3)
        updated = self.net(self.x,self.pos,dict(k=3,role="decision"),self.codes)[1]
        self.assertTrue(torch.equal(h[self.codes!=4],updated[self.codes!=4]))
        self.assertFalse(torch.equal(h[self.codes==4],updated[self.codes==4]))

    def test_all_suites(self):
        ds = dataset(1)
        archived = np.stack([r.dt.predict(r.joint.ShortJoint(self.net.base,"T1C"),ds,k)[0].numpy()
                             for k in (1,2,3)],axis=1)
        for suite in r.SUITES:
            with self.subTest(suite=suite),redirect_stdout(io.StringIO()):
                data,results,basis = r.replay(self.net,ds,[self.codes],suite,archived)
                self.assertEqual(results["K3"]["attn_calls"],36)
                self.assertEqual(results["K3"]["mac_ratio_vs_k3"],1.)
                if suite=="split":
                    self.assertEqual(results["attn3"]["ffn_calls"],28)
                    self.assertEqual(results["ffn3"]["attn_calls"],28)
                if suite=="interventions":
                    self.assertEqual(results["skip3"]["ffn_calls"],32)
                    self.assertEqual(results["drop6"]["attn_calls"],34)
                scores = {k:r.rank.rank_scores(z,ds[1].numpy()) for k,z in zip(results,data["logits"])}
                summary,md = r.summarize([(scores,results,3)],[42],np.arange(2),suite)
                json.dumps(summary,allow_nan=False)
                self.assertIn("K2 − K3",md)
                data["logits"][1,0,0] += 1
                with self.assertRaisesRegex(ValueError,"K2"):
                    r.verify_logits(data["logits"],r.plan(suite,basis),archived)


if __name__=="__main__":
    unittest.main()
