"""T4 tests. Only tiny random CPU models and temporary artifacts."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import residual_preserve as p
from attention.test_decision import model, dataset, CPU


class ResidualTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ds = dataset()
        self.x,self.pos,_ = self.ds[0][0]

    def test_original_and_two_calls(self):
        for arm in p.ARMS:
            lm = model()
            ref = p.dt.Decision(lm,"B0").eval()(self.x,self.pos,1)
            net = p.Residual(lm,arm)
            net.train()
            self.assertFalse(net.base.training)
            self.assertEqual([k for k,v in net.named_parameters() if v.requires_grad],["A","B"])
            self.assertEqual(net.A.numel()+net.B.numel(),16*net.hidden_size)
            self.assertFalse(net.B.any())
            calls=[]
            layer = lm.model.layers[6]
            with layer.register_forward_hook(lambda *args: calls.append(1)):
                self.assertTrue(torch.equal(net(self.x,self.pos,1),ref))
                self.assertEqual(len(calls),1)
                self.assertTrue(torch.equal(net(self.x,self.pos,2),ref))
                self.assertEqual(len(calls),3)
            with self.assertRaises(ValueError):
                net(self.x,self.pos,3)

    def test_input_difference_and_precision(self):
        for arm in p.ARMS:
            net = p.Residual(model(),arm)
            h0,h1,h2 = (torch.randn(2,7,net.hidden_size).bfloat16() for _ in range(3))
            with torch.no_grad():
                net.B.normal_()
            u = h2.float()-h1.float() if arm=="T4C" else h1.float()-h0.float()
            expected = (h1.float()+u@net.A.T@net.B.T).bfloat16()
            with torch.autocast("cpu",dtype=torch.bfloat16):
                actual = net.correct(h0,h1,h2,self.pos[:,-1])
            self.assertTrue(torch.equal(actual,expected))

    def test_k1_exact_after_nonzero_projection(self):
        for arm in p.ARMS:
            net = p.Residual(model(),arm)
            ref = p.dt.predict(net,self.ds,1)[0].numpy()
            m,_ = p.probe(net,self.ds,ref,initial=True)
            self.assertEqual(m["relative_drift"],0)
            self.assertGreater(m["second_rms"],0)
            with torch.no_grad():
                net.B.fill_(.1)
            m,_ = p.probe(net,self.ds,ref)
            self.assertTrue(m["k1_exact"])
            self.assertGreater(m["logit_rms"],0)
            self.assertGreater(m["effective_rms"],0)
            with self.assertRaisesRegex(ValueError,"start"):
                p.probe(net,self.ds,ref,initial=True)
            with self.assertRaisesRegex(ValueError,"K1"):
                p.probe(net,self.ds,ref+1)

    def test_training_and_strict_reload(self):
        for arm in p.ARMS:
            with self.subTest(arm=arm), TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
                root = Path(tmp)
                lm = model()
                base = p.dt.Decision(lm,"B0")
                p.dt.tr.save_state(base,root/"source.pt")
                ref = p.dt.predict(base,self.ds,1)[0].numpy()
                net = p.Residual(lm,arm)
                args = SimpleNamespace(run_id="tmp",arm=arm,seed=42,micro_scale=1.,smoke=True)
                cfg = p.configuration(args,net,{"data_manifest":{}},26,dict(cost=dict(seconds=1.,layer_tokens=100)))
                t = p.train(net,self.ds,cfg,root)
                self.assertEqual(t["updates"],2)
                self.assertEqual(t["layer_tokens"],28*32)
                self.assertEqual(t["gradients"][0]["A"],0)
                self.assertGreater(t["gradients"][0]["B"],0)
                self.assertGreater(t["gradients"][1]["A"],0)
                self.assertGreater(t["ba_frobenius"],0)
                self.assertTrue(p.frozen_equal(root/"best.pt",root/"source.pt"))
                after,final = p.probe(net,self.ds,ref)
                fresh = p.dt.reload_model(p.Residual(model(),arm),root/"best.pt")
                restored,z = p.probe(fresh,self.ds,ref)
                self.assertTrue(torch.equal(final,z))
                self.assertEqual(after,restored)
                with torch.no_grad():
                    fresh.base.lm_head.weight[0,0] += 1
                p.dt.tr.save_state(fresh,root/"changed.pt")
                with self.assertRaisesRegex(ValueError,"Frozen"):
                    p.frozen_equal(root/"changed.pt",root/"source.pt")


if __name__=="__main__":
    unittest.main()
