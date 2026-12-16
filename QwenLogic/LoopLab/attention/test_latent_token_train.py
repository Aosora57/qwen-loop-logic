"""Miniature CPU updates, replay and schedule checks for V3."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from attention import latent_token_train as lt
from attention import short_joint
from attention.test_decision import model
from attention.test_latent_tokens import mixed


def data():
    x,pos = mixed()
    return [(x,pos,torch.arange(2)),(x.flip(0),pos.flip(0),torch.arange(2,4))],torch.tensor([1,0,0,1]),74


def args(arm,smoke=True):
    return argparse.Namespace(arm=arm,seed=42,smoke=smoke,micro_scale=1.,deterministic=True,run_id="tmp")


INFO = dict(environment=dict(device="cpu",python="",torch="",transformers="",numpy="",torch_cuda=None,torch_hip=None),
            data_manifest={},source_sha256={},model_sha256={},precision={})


class Train(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ds = data()

    def test_microbatch_membership(self):
        x = torch.zeros(48,200)
        p = torch.full((len(x),7),198)
        for partition in range(5):
            shape = lt.geometry((x,p,torch.arange(len(x))),16,partition,1.)
            limit = lt.dt.tr.MICRO_TOKEN_BUDGET[partition] if partition else 2350
            self.assertEqual(shape["microbatches"][0]["n"],limit//200)
            self.assertEqual(shape["width"],216)
            self.assertEqual(sum(r["valid_tokens"] for r in shape["microbatches"]),48*215)
            self.assertEqual(sum(r["padded_tokens"] for r in shape["microbatches"]),48*216)
            self.assertEqual(lt.compute.costs(shape,[1,3])["layer_tokens"],48*216*64)

    def test_n0_matches_original_updates(self):
        for arm,base in (("V3A",lt.dt.Decision(model(),"B0")),("V3C",short_joint.ShortJoint(model(),"T1C"))):
            net = lt.LatentModel(model(),arm,42)
            state = lt.training_state(net,torch.device("cpu"))
            old = lt.dt.training_state(base,torch.device("cpu"))
            scheduler = lt.dt.tr._scheduler(old[-1],801)
            partition = 4 if arm=="V3A" else 0
            if partition:
                lt.dt.update(base,self.ds,0,partition,.005,old,scheduler)
            else:
                lt.transfer.update(base,self.ds,0,.005,old,scheduler)
            shape = lt.geometry(self.ds[0][0],0,partition,.005)
            lt.update(net,self.ds,0,net.spec["joint_budgets"] or [1],shape,state,lt.dt.tr._scheduler(state[2],801))
            for a,b in zip(net.parameters(),base.parameters(),strict=True):
                self.assertTrue(torch.equal(a,b))

    def test_mixed_copy(self):
        net = lt.LatentModel(model().bfloat16(),"V3D",42)
        params,masters,_,index = lt.training_state(net,torch.device("cpu"))
        self.assertIs(params[index],net.reasoning_tokens)
        self.assertEqual({m.dtype for m in masters},{torch.float32})
        with torch.no_grad():
            for i,m in enumerate(masters):
                m.fill_(.123456+i)
        with patch.object(torch,"_foreach_copy_",side_effect=AssertionError):
            lt.copy_back(params,masters)
        for p,m in zip(params,masters,strict=True):
            self.assertTrue(torch.equal(p,m.to(p.dtype)))

    def test_smoke(self):
        for arm in lt.TRAIN_ARMS:
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
                out = Path(tmp)
                def fresh():
                    return lt.LatentModel(model(),arm,42)
                net = fresh()
                cfg = lt.configuration(args(arm),net,INFO,74)
                meta = lt.train(net,self.ds,self.ds,cfg,out)
                lt.smoke_reload(net,self.ds,meta,out,fresh)
                self.assertEqual(meta["updates"],2)
                self.assertEqual(meta["reload_max_diff"],0.)
                learn = net.spec["token_trainable"]
                self.assertEqual(learn,meta["master"]["token_index"] is not None)
                self.assertEqual(learn,meta["initial_effect"]["max_abs_diff"]>0)
                for step in meta["steps"]:
                    self.assertEqual(len(step["token_grad"]),net.spec["token_rows"] if learn else 0)
                    self.assertEqual(learn,min(step["token_update"])>0)
                    self.assertTrue(all(0<g<=1.0001 for g in step["token_grad_clipped"]))
                self.assertEqual(sum(meta["budget_hist"]),2 if net.single else 4)

    def test_dev_replay(self):
        rows = [dict(example_id=f"a{i}",answer=int(y)) for i,y in enumerate(self.ds[1])]
        spec = args("V3D",False)
        real = lt.configuration
        def reduced(*a):
            cfg = real(*a)
            cfg["hyperparameters"].update(schedule_steps=6,selection_steps=[2,4,6])
            return cfg
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(
                lt.dt,"index_rows",return_value=rows),patch.object(lt,"configuration",reduced):
            out = Path(tmp)
            net = lt.LatentModel(model(),spec.arm,spec.seed)
            cfg = reduced(spec,net,INFO,74)
            lt.save_json(out/"config.json",cfg)
            meta = lt.train(net,self.ds,self.ds,cfg,out)
            meta.update(config_sha256=lt.sha(out/"config.json"),checkpoint_sha256=lt.sha(out/"best.pt"))
            lt.save_json(out/"train.json",meta)
            def evaluate():
                return lt.evaluate(spec,out,INFO,lt.LatentModel(model(),spec.arm,spec.seed),rows,self.ds)
            lt.save_json(out/"train.json",dict(meta,candidates_sha256="bad"))
            with self.assertRaisesRegex(ValueError,"digest"):
                evaluate()
            self.assertFalse((out/"dev.npz").exists())
            lt.save_json(out/"train.json",meta)
            ev = evaluate()
            self.assertEqual(ev["initial_sha256"],lt.sha(out/"initial.npz"))
            self.assertEqual(ev["tokens"],meta["history"][meta["chosen"]-1]["tokens"])
            with np.load(out/"dev.npz") as f,np.load(out/"candidates.npz") as c:
                np.testing.assert_array_equal(f["logits"][:,2],c["logits"][:,meta["chosen"]-1])
            with self.assertRaisesRegex(ValueError,"already"):
                evaluate()


if __name__=="__main__":
    unittest.main()
