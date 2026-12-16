"""CPU-only checks of token-only LR and isolation from the frozen V3 training loop."""
from contextlib import redirect_stdout
import copy
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from attention import latent_lr_probe as probe
from attention.test_latent_token_train import INFO,args,data,model

base = probe.base
CPU = torch.device("cpu")


def net():
    return base.LatentModel(model(),"V3D",42)


def probe_args():
    a = args("V3D")
    a.run_id = "latent_lr5smoke01"
    a.eval = False
    return a


class Probe(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_schedule_group_membership(self):
        m = net()
        params,masters,opt,idx = probe.training_state(m,CPU)
        self.assertIs(params[idx],m.reasoning_tokens)
        self.assertIs(opt.param_groups[1]["params"][0],masters[idx])
        self.assertEqual(len(opt.param_groups[1]["params"]),1)
        self.assertEqual(len(opt.param_groups[0]["params"]),len(masters)-1)
        sch = base.dt.tr._scheduler(opt,801)
        rates = []
        for _ in range(801):
            a,b = [g["lr"] for g in opt.param_groups]
            self.assertTrue(math.isclose(b,5*a,rel_tol=1e-12))
            rates.append(b)
            opt.step()
            sch.step()
        self.assertEqual(max(rates),5e-5)
        self.assertEqual(len(base.training_state(net(),CPU)[2].param_groups),1)

    def test_isolated_smoke(self):
        ds = data()
        baseline = net()
        a = args("V3D")
        a.run_id = "latent_smoke01"
        cfg = base.configuration(a,baseline,INFO,ds[2])
        original = base.update
        module = probe.runner()
        self.assertIs(base.update,original)
        self.assertIsNot(module.update,original)
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root = Path(tmp)
            base.save_json(root/"config.json",cfg)
            t = base.train(baseline,ds,ds,cfg,root)
            t["config_sha256"] = base.sha(root/"config.json")
            base.save_json(root/"train.json",t)
            info = dict(INFO,source_sha256={probe.SOURCE:base.sha(Path(probe.__file__))})
            m = net()
            with patch.object(base.dt.tr,"run_dir",return_value=root):
                new = module.configuration(probe_args(),m,info,ds[2])
                with self.assertRaisesRegex(ValueError,"initialization"):
                    module.configuration(probe_args(),base.LatentModel(model(),"V3D",43),info,ds[2])
            self.assertEqual(new["initialization"],cfg["initialization"])
            self.assertEqual(new["lr_reference"]["train_sha256"],base.sha(root/"train.json"))
            sub = root/"probe"
            sub.mkdir()
            r = module.train(m,ds,ds,new,sub)
            module.smoke_reload(m,ds,r,sub,net)
            probe.check_trace(r,new,t["steps"][0])
            self.assertTrue(all(abs(v-5)<.05 for v in r["steps"][0]["token_update_ratio"]))
            self.assertEqual(r["steps"][0]["token_grad"],t["steps"][0]["token_grad"])
            self.assertGreater(r["initial_effect"]["changed_logits"],0)
            r["steps"][1]["token_lr"] = r["steps"][1]["lr"]
            with self.assertRaisesRegex(ValueError,"LR"):
                probe.check_trace(r,new,t["steps"][0])
            self.assertIs(base.update,original)

    def test_first_backbone_update_equal(self):
        m1,m5 = net(),net()
        ds = data()
        shape = base.geometry(ds[0][0],8,0,1.)
        rows = []
        for m,factory in [(m1,base.training_state),(m5,probe.training_state)]:
            state = factory(m,CPU)
            sch = base.dt.tr._scheduler(state[2],801)
            rows.append(base.update(m,ds,0,[1,3],shape,state,sch))
        for old,new in zip(m1.base.parameters(),m5.base.parameters(),strict=True):
            self.assertTrue(torch.equal(old,new))
        self.assertTrue(torch.equal(m1.initial_tokens,m5.initial_tokens))
        self.assertFalse(torch.equal(m1.reasoning_tokens,m5.reasoning_tokens))
        self.assertTrue(all(abs(b/a-5)<.05 for a,b in zip(rows[0]["token_update"],rows[1]["token_update"])))

    def test_run_guard(self):
        a = probe_args()
        probe.check_args(a)
        for k,v in (("run_id","latent_token01"),("seed",43),("arm","V3B"),("smoke",False),("micro_scale",.5)):
            bad = copy.copy(a)
            setattr(bad,k,v)
            with self.assertRaisesRegex(ValueError,"isolated"):
                probe.run(bad)


if __name__=="__main__":
    unittest.main()
