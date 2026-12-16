"""Synthetic CPU tests only. No real data, devices or checkpoints."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_util_train as u
from attention.latent_token_model import LatentModel,starts,causal_mask
from attention.test_decision import model
from attention.test_latent_tokens import mixed


def config(arm):
    return Namespace(arm=arm,run_id="tiny",seed=42,micro_scale=1.,smoke=True,eval=False,deterministic=True)


def dataset():
    x,p = mixed()
    return [(x,p,torch.arange(2)+2*i) for i in range(2)],torch.tensor([0,1,2,3]),74


class TrainTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x,self.p = mixed()
        self.lm = model()

    @torch.no_grad()
    def test_native_and_matched_pool(self):
        x,p = self.x,self.p
        heads = []
        for arm in u.ARMS:
            net = u.UtilModel(self.lm,arm,42).eval()
            old = LatentModel(self.lm,"V3D" if net.n_tokens else "V3C",42)
            if net.classifier is not None:
                heads.append(u.hashes(net))
            for k in (1,2,3):
                seen = {}
                def observe(event,step,h):
                    seen[event] = h
                native = old(x,p,k,observer=observe)
                end = starts(p)+net.n_tokens
                def states(key):
                    return torch.stack([row[i-8:i] for row,i in zip(seen[key],end)])
                if net.spec["aux_weight"]:
                    z,aux = net(x,p,k,return_aux=True)
                    self.assertTrue(torch.equal(native,z) and torch.equal(native,net(x,p,k)))
                    self.assertTrue(torch.equal(aux,net.classifier(states("step").mean(1))))
                    mask = causal_mask(p,x.shape[1],net.n_tokens)
                    self.assertTrue(torch.equal(net(x,p,k,mask=mask),old(x,p,k,mask=mask)))
                else:
                    h = states("suffix")
                    norm = self.lm.model.norm
                    expected = (net.classifier(norm(h.mean(1))) if net.classifier is not None
                                else norm(h[:,-1])@self.lm.lm_head.weight[32:36].T)
                    self.assertTrue(torch.equal(net(x,p,k),expected))
        self.assertEqual(len(heads),4)
        self.assertTrue(all(h==heads[0] for h in heads))

    def test_objective_and_checkpoint(self):
        x,p,y = self.x,self.p,torch.tensor([1,2])
        for arm in ("V41A","V41T","V42A","V42B"):
            net = u.UtilModel(self.lm,arm,42).train()
            with torch.no_grad():
                shallow = net(x,p,1)
                if arm.startswith("V41"):
                    deep,z = net(x,p,3,return_aux=True)
                    aux = F.cross_entropy(z,y,reduction="none")
                else:
                    deep = net(x,p,3)
                    aux = torch.zeros(len(x))
                expect = .5*(u.base.transfer.loss(shallow,y)+u.base.transfer.loss(deep,y))+.1*aux
            grads = []
            for flag in (False,True):
                net.checkpoint = flag
                net.zero_grad(set_to_none=True)
                actual,ce = u.objective(net,x,p,y)
                self.assertTrue(torch.equal(actual,expect) and torch.equal(aux,ce))
                actual.mean().backward()
                grads.append({name:param.grad.clone() for name,param in net.named_parameters()})
            for name in grads[0]:
                self.assertTrue(torch.equal(grads[0][name],grads[1][name]),(arm,name))

    def test_bfloat16_recompute_update(self):
        ds = dataset()
        for arm in ("V41A","V41T"):
            net = u.UtilModel(model().bfloat16(),arm,42)
            other = u.UtilModel(model().bfloat16(),arm,42,checkpoint=True)
            other.load_state_dict(net.state_dict())
            entries = []
            for variant in (net,other):
                state = u.base.training_state(variant,torch.device("cpu"))
                schedule = u.dt.tr._scheduler(state[2],801)
                shape = u.base.geometry(ds[0][0],variant.n_tokens,0,1.)
                entries.append(u.update(variant,ds,0,[1,3],shape,state,schedule))
            for name,value in net.state_dict().items():
                self.assertTrue(torch.equal(value,other.state_dict()[name]),(arm,name))
            for key,value in entries[0].items():
                if not key.startswith("recompute_"):
                    self.assertEqual(value,entries[1][key],(arm,key))

    def test_six_smokes_and_reload(self):
        ds = dataset()
        for arm in u.ARMS:
            with self.subTest(arm=arm),TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
                module = u.runner(checkpoint=True)
                net = module.LatentModel(model().bfloat16(),arm,42)
                info = dict(environment=dict(device="cpu"),data_manifest={})
                cfg = module.configuration(config(arm),net,info,ds[2])
                meta = module.train(net,ds,ds,cfg,Path(d))
                module.smoke_reload(net,ds,meta,Path(d),lambda:module.LatentModel(model().bfloat16(),arm,42))
                self.assertEqual(meta["reload_max_diff"],0)
                self.assertEqual(meta["updates"],2)
                self.assertEqual(meta["recompute_layer_tokens"],meta["layer_tokens"])
                self.assertEqual(meta["recompute_flops"],meta["forward_flops"])
                self.assertEqual(set(cfg["new_param_names"]),set(meta["new_param_delta"]))
                if net.classifier is not None:
                    self.assertNotEqual(cfg["classifier_init"],u.hashes(net))
                    self.assertEqual(meta["history"][0]["classifier_sha256"],u.hashes(net))
                json.dumps([meta,cfg],allow_nan=False)
        self.assertNotIn("V41A",u.base.ARMS)

    def test_candidate_replay_and_auxiliary_archive(self):
        rows = [dict(example_id=str(i),answer=i) for i in range(4)]
        ds = dataset()
        module = u.runner()
        args = config("V41A")
        args.smoke = False
        env = dict.fromkeys("device python torch transformers numpy torch_cuda torch_hip".split(),"cpu")
        info = dict(environment=env,data_manifest={},precision={},model_sha256={},source_sha256={})
        # Compress only the fixture's epoch lengths and selection boundaries.
        def small(*a):
            cfg = u.configuration(*a)
            cfg["hyperparameters"].update(schedule_steps=6,selection_steps=[2,4,6])
            return cfg
        def update(net,*a):
            return dict(u.update(net,*a),classifier_sha256=u.hashes(net))
        module.configuration,module.update = small,update
        net = module.LatentModel(model().bfloat16(),args.arm,42)
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()),patch.object(
                u.dt,"index_rows",return_value=rows),patch.object(u.dt.tr,"EVAL_INDEX",Path(d)/"index"):
            out = Path(d)
            (out/"index").write_text("synthetic")
            cfg = small(args,net,info,ds[2])
            module.save_json(out/"config.json",cfg)
            meta = module.train(net,ds,ds,cfg,out)
            meta.update(checkpoint_sha256=u.sha(out/"best.pt"),config_sha256=u.sha(out/"config.json"))
            module.save_json(out/"train.json",meta)
            args.eval = True
            fresh = module.LatentModel(model().bfloat16(),args.arm,42)
            result = module.evaluate(args,out,info,fresh,rows,ds)
            self.assertTrue(result["exact_selected"])
            self.assertEqual(result["aux_dev_sha256"],u.sha(out/"aux_dev.npz"))
            self.assertEqual(result["dev_sha256"],u.sha(out/"dev.npz"))
            self.assertEqual(result["classifier_sha256"],meta["history"][meta["chosen"]-1]["classifier_sha256"])
            with self.assertRaises(ValueError):
                module.evaluate(args,out,info,fresh,rows,ds)

    def test_invalid_seed(self):
        args = config("V41A")
        args.seed = 43
        with self.assertRaises(ValueError):
            u.run(args)


if __name__=="__main__":
    unittest.main()
