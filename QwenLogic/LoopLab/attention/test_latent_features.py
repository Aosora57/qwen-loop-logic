"""Frozen V4-0 synthetic tests. No source checkpoints or real examples."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_features as f
from attention.test_decision import model
from attention.test_latent_tokens import mixed


class TestFeatures(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x,self.p = mixed()
        self.ends = self.p[:,1:6].clone()
        self.ends[:,-1] = f.starts(self.p)-1
        self.rows = [dict(example_id=42,text=t,answer=a) for t,a in (("stem A",1),("stem B",2))]
        ix = torch.tensor([1,0])
        self.ds = ([(self.x[ix],self.p[ix],ix)],torch.tensor([1,2]),37)

    def test_exact_endpoints(self):
        bounds = [1,2,3,4,5,6]
        self.assertEqual(f.endpoints(bounds,[(0,1),(1,2),(1,2),(2,3),(3,4),(4,5),(5,7)]),[2,3,4,5,6])
        cols = f.columns(self.p,8,self.ends)
        self.assertEqual(cols[0].tolist(),[1,2,3,4,7,24,7,*range(8,16)])
        self.assertEqual(cols[1].tolist(),[1,2,3,5,10,27,10,*range(11,19)])
        self.assertTrue(torch.equal(f.columns(self.p,0,self.ends)[:,5],self.p[:,-1]))

    @torch.no_grad()
    def test_all_sources(self):
        with TemporaryDirectory() as d:
            file = Path(d)/"best.pt"
            for arm,(_,name) in f.SOURCES.items():
                lm = model().bfloat16()
                original = f.ShortJoint(lm,name) if arm=="C" else f.LatentModel(lm,name,42)
                f.dt.tr.save_state(original,file)
                net = f.frozen(model().bfloat16(),arm,file)
                self.assertFalse(any(p.requires_grad for p in net.parameters()))
                data = f.collect(net,arm,self.ds,self.rows,"train",self.ends)
                self.assertEqual(data["ids"],["42","42"])
                self.assertEqual(data["stem_group"].tolist(),[0,1])
                self.assertEqual(data["all_logits"].shape,(2,1,4))
                self.assertEqual(data["post"].shape,(2,7 if arm=="C" else 15,lm.lm_head.weight.shape[1]))
                self.assertTrue(torch.equal(data["post"][:,4],data["post"][:,6]))
                self.assertTrue(torch.equal(f.readout(net,data["post"][:,-1]),data["last_logits"]))
                expected = torch.stack([f.dt.predict(original,self.ds,j)[0] for j in original.spec["budgets"]],1)
                with patch.object(f.dt,"check_dev",return_value=[dict(stem_group=i) for i in (3,5)]):
                    dev = f.collect(net,arm,self.ds,self.rows,"dev",self.ends,expected)
                    self.assertTrue(torch.equal(dev["all_logits"],expected))
                    self.assertEqual(dev["stem_group"].tolist(),[3,5])
                    self.assertTrue(torch.equal(data["logits"],dev["logits"]))
                    with self.assertRaisesRegex(ValueError,"logits differ"):
                        f.validate(dev,arm,self.rows,"dev",data["post"].shape[-1],expected+1)
                for stage in data["stages"]:
                    self.assertTrue(torch.equal(data[stage],dev[stage]))

    def test_load_and_hash(self):
        with TemporaryDirectory() as d,patch.object(f,"ROOT",Path(d)),patch.object(
                f.dt.tr,"load_chinese_splits",return_value=(self.rows,[],[])):
            path = f.folder("demo","C")
            path.mkdir(parents=True)
            origin = f.ROOT/"t101/T1C/s42"
            origin.mkdir(parents=True)
            hashes = {}
            for name in ("config.json","best.pt","dev.npz"):
                (origin/name).write_bytes(name.encode())
                hashes[name] = f.sha(origin/name)
            data = dict(ids=["42","42"],gold=self.ds[1],stem_group=torch.arange(2),
                        stages=f.stages("C"),slots=f.slots("C"),last_logits=torch.zeros(2,4),
                        logits=torch.ones(2,4),all_logits=torch.ones(2,1,4))
            for key in data["stages"]:
                data[key] = torch.randn(2,7,1024,dtype=torch.bfloat16)
            file = path/"train.pt"
            torch.save(data,file)
            f.write(path/"summary.json",dict(arm="C",run_id="demo",seed=42,exact_dev=True,
                    source=dict(run_id="t101",arm="T1C",seed=42,sha256=hashes),
                    script_sha256=f.sha(Path(f.__file__)),files={file.name:f.sha(file)}))
            actual = f.load_features("demo","C","train")
            self.assertTrue(torch.equal(actual["post"],data["post"]))
            file.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                f.load_features("demo","C","train")

    def test_guard(self):
        for run,arm in [("../test","D"),("latent_token01","D"),("test","unknown")]:
            with self.assertRaises(ValueError):
                f.folder(run,arm)
        with TemporaryDirectory() as d,patch.object(f,"ROOT",Path(d)):
            f.folder("demo","B").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,"Existing"):
                f.run("demo","B")


if __name__=="__main__":
    unittest.main()
