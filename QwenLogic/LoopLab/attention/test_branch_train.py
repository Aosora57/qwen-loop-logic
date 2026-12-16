"""Tiny CPU regressions for the U4 branch controls and cost audit."""
from contextlib import redirect_stdout
import io
import json
import numpy as np
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import branch_train as u,branch_report as audit
from attention.test_decision import dataset,model,CPU
from common import loss


class BranchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ds = dataset()
        self.x,self.pos,_ = self.ds[0][0]

    def build(self,arm):
        lm = model()
        basis = u.replay.cost_basis(lm.config,u.batch_shapes(self.ds))
        return u.Branch(lm,arm,basis),basis

    def test_replay_identity_and_calls(self):
        for arm,branch in u.BRANCH.items():
            net,basis = self.build(arm)
            original = u.replay.Replay(net.base)
            for k in net.spec["budgets"]:
                expected,_ = original(self.x,self.pos,dict(k=k,branch=branch))
                self.assertTrue(torch.equal(net(self.x,self.pos,k),expected))
            base = u.dt.Decision(net.base,"B0")
            self.assertTrue(torch.equal(base(self.x,self.pos,1),net(self.x,self.pos,1)))
            costs = u.measure(net,self.ds)
            self.assertEqual(costs["3"][branch+"_calls"],36)
            self.assertEqual(costs["3"]["ffn_calls" if branch=="attn" else "attn_calls"],28)
            self.assertEqual(costs["1"]["attn_calls"],28)
            self.assertEqual(costs["1"]["ffn_calls"],28)
            k = net.spec["extrapolation_k"]
            self.assertGreater(k,3)
            ratio = abs(costs[str(k)]["mac_ratio_vs_k3"]-1)
            self.assertLess(ratio,abs(costs["3"]["mac_ratio_vs_k3"]-1))
            with self.assertRaises(ValueError):
                net(self.x,self.pos,11)

    def test_supervision_and_gradients(self):
        for arm in u.BRANCH:
            net,_ = self.build(arm)
            y = self.ds[1][:2]
            objective,stats = u.joint.transfer.objective(net,self.x,self.pos,y)
            expected = sum(loss(net(self.x,self.pos,k),y) for k in (1,3))*.5
            self.assertTrue(torch.equal(objective,expected))
            self.assertFalse(stats["weighted_aux_loss"].any())
            objective.mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_branch_report(self):
        groups = np.array([0,1,1,2])
        labels = np.zeros(4,dtype=int)
        a = audit.rank.rank_scores(np.eye(4),labels)
        b = audit.rank.rank_scores(np.eye(4)[[0,0,1,2]],labels)
        scores = {"U4A":{k:a for k in [1,2,3]},"U4B":{k:b for k in [1,2,3,6]}}
        metrics,paired = audit.analyze(scores,groups)
        self.assertEqual(paired["U4B@K3 − U4A@K3"]["fixed"],1)
        self.assertIn("U4B@K6 − U4A@K3",paired)
        resources = {}
        basis = dict(attn_macs=300,ffn_macs=400,readout_macs=4,padded_tokens=12)
        for arm,items in scores.items():
            dev = audit.dev_costs(arm,items,basis)
            epoch = audit.epoch_cost(arm,dev,basis)
            resources[arm]=dict(dev_costs=dev,epoch_cost=epoch,train_cost=epoch,train_card=3,
                eval_card=4,train_seconds=10,train_peak_gib=5,chosen=2,
                latency={str(k):dict(ms_per_sample=1,peak_gib=2) for k in items})
            self.assertEqual(epoch["partial_layer_tokens"],0 if arm=="U4A" else 96)
        obj = dict(metrics=metrics,paired=paired,resources=resources,run_id="demo")
        self.assertIn("U4B@K6",audit.render(obj))
        json.dumps(obj,allow_nan=False)

    def test_smoke(self):
        for arm in u.BRANCH:
            with self.subTest(arm=arm),TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
                net,basis = self.build(arm)
                args = SimpleNamespace(run_id="tiny",arm=arm,deterministic=True,smoke=True,micro_scale=1.,seed=42)
                cfg = u.joint.configuration(args,net,dict(environment=dict(device="cpu"),data_manifest={}),26)
                cfg.update(train_shapes=u.batch_shapes(self.ds),dev_costs=u.measure(net,self.ds))
                self.assertEqual(cfg["selection_budget"],3)
                self.assertEqual(cfg["hyperparameters"]["microbatch_token_budget"],2350)
                t = u.train(net,self.ds,self.ds,cfg,Path(tmp))
                self.assertEqual(t["updates"],2)
                self.assertEqual(t["history"][0]["budget_hist"],[0,2,0,2,0])
                self.assertEqual(t["train_cost"]["partial_layer_tokens"],8*28)
                self.assertEqual(t["train_cost"]["macs"],cfg["dev_costs"]["1"]["macs"]+cfg["dev_costs"]["3"]["macs"])
                loaded = u.dt.reload_model(u.Branch(model(),arm,basis),Path(tmp)/"best.pt")
                for k in cfg["budgets"]:
                    self.assertTrue(torch.equal(u.dt.predict(loaded,self.ds,k)[0],u.dt.predict(net,self.ds,k)[0]))


if __name__=="__main__":
    unittest.main()
