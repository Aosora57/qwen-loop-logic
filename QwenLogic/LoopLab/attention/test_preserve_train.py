"""T2/T3F synthetic CPU gradient, schedule, alignment and reload checks."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import preserve_train as p, first_pass_replay as first
from attention.test_decision import dataset, model, CPU
from attention.transfer_train import transfer


class PreserveTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_d_stop_gradient_matches_s4a(self):
        x = torch.tensor([[5.,0,0,0],[0.,0,0,0],[0.,5,0,0]],requires_grad=True)
        y = torch.zeros(3,dtype=torch.long)
        z = torch.randn_like(x,requires_grad=True)
        _, stats = p.objective("T2D",x,z,y)
        expected,_ = transfer(x,z,y,"S4A")
        self.assertEqual(stats["active"].tolist(),[True,False,False])
        torch.testing.assert_close(stats["weighted_aux_loss"],expected)
        stats["weighted_aux_loss"].sum().backward()
        self.assertIsNone(x.grad)
        self.assertTrue(z.grad[0].any())
        self.assertFalse(z.grad[1:].any())

    def test_c_correct_only_full_denominator(self):
        frozen = torch.tensor([[.1,.0,.0,.0],[0.,5.,0.,0.]],requires_grad=True)
        x,z = [torch.randn(2,4,requires_grad=True) for _ in range(2)]
        y = torch.tensor([0,0])
        value, stats = p.objective("T2C",x,z,y,frozen)
        base,_ = p.objective("T2B",x,z,y)
        self.assertEqual(stats["active"].tolist(),[True,False])
        q = frozen[0].detach().softmax(-1)
        kl = (q * (q.log()-x[0].log_softmax(-1))).sum()
        torch.testing.assert_close(value.mean(),base.mean()+.05*kl)
        stats["weighted_aux_loss"].sum().backward()
        self.assertIsNone(frozen.grad)
        self.assertIsNone(z.grad)
        self.assertFalse(x.grad[1].any())

    def test_cache_uses_only_original_even_for_risk(self):
        rows = [dict(example_id="x",text="题干",question=q,answer=0,options=["甲","甲","乙","丙"])
                for q in ("一","二")]
        z = np.arange(32,dtype=np.float32).reshape(2,4,4)
        arrays = dict(**p.cache.identity(rows),position_logits=z,orders=p.cache.perm.ORDERS)
        self.assertFalse(arrays["keep"].any())
        with TemporaryDirectory() as d:
            path = Path(d)/"scores.npz"
            np.savez(path,**arrays)
            np.testing.assert_array_equal(p.original_logits(path,rows),z[:,0])
            with self.assertRaisesRegex(ValueError,"row_sha256"):
                p.original_logits(path,rows[::-1])
            arrays["orders"] = arrays["orders"][::-1]
            np.savez(path,**arrays)
            with self.assertRaisesRegex(ValueError,"orders"):
                p.original_logits(path,rows)

    def test_schedule_and_start(self):
        net=p.backbone(model(),"T2B")
        st,scheduler=p.optimizer(net,CPU)
        self.assertFalse(st[-1].state)
        self.assertEqual(scheduler.base_lrs,[1e-6])
        self.assertAlmostEqual(st[-1].param_groups[0]["lr"],1e-6/16)
        original=p.dt.predict(net,dataset(),1)[0].numpy()
        with self.assertRaisesRegex(ValueError,"K1"):
            p.verify_start(net,dataset(),original+1)
        self.assertEqual(p.dt.tr.HYPER["lr"],1e-5)

    def test_t3f_matches_first10(self):
        ds=dataset(1)
        x,pos,_=ds[0][0]
        lm=model()
        net=p.backbone(lm,"T3F")
        ref=first.Replay(lm,"B0")
        for k,name in [(1,"B0"),(2,"first10")]:
            self.assertTrue(torch.equal(net(x,pos,k),ref(x,pos,name)))
        self.assertFalse(torch.equal(net(x,pos,2),ref(x,pos,"euler")))

    def test_all_smoke_and_reload(self):
        ds=dataset()
        for arm in p.ARMS:
            with self.subTest(arm=arm),TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
                net=p.backbone(model(),arm)
                base=p.dt.Decision(net.base,"B0")
                p.verify_start(net,ds,p.dt.predict(base,ds,1)[0].numpy())
                args=SimpleNamespace(arm=arm,run_id="tmp",seed=42,smoke=True,deterministic=True,micro_scale=1.)
                info=dict(environment=dict(device="cpu"),data_manifest={})
                init=dict(cost=dict(seconds=1.,layer_tokens=500))
                frozen=torch.randn(4,4) if arm=="T2C" else None
                teacher=dict(cost=dict(layer_tokens=50,seconds=.5)) if arm=="T2C" else None
                cfg=p.configuration(args,net,info,ds[2],init,teacher)
                result=p.train(net,ds,ds,frozen,cfg,Path(tmp))
                self.assertEqual(result["updates"],2)
                self.assertEqual(result["layer_tokens"],28*(28 if arm=="T2A" else 60))
                self.assertEqual(result["cost"]["full_with_abcd"]["layer_tokens"],
                                 result["layer_tokens"]+(550 if arm=="T2C" else 500))
                fresh=p.dt.reload_model(p.backbone(model(),arm),Path(tmp)/"best.pt")
                for k in cfg["budgets"]:
                    self.assertTrue(torch.equal(p.dt.predict(fresh,ds,k)[0],p.dt.predict(net,ds,k)[0]))


if __name__=="__main__":
    unittest.main()
