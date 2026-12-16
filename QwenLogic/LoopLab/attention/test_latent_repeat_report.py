"""Synthetic CPU tests of the V42B paired replication report."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_repeat_report as r
from verify_decision import intervals


def fixture():
    y = np.zeros(10,dtype=int)
    groups = np.array([0,0,1,2,3,4,5,6,7,7])
    wrong = np.ones((3,2,len(y),3),int)
    wrong[:,:,:3] = 0
    wrong[:,1,:,0] = 0
    wrong[0,1,3,2] = 0
    wrong[1,1,3:6,2] = 0
    wrong[2,1,:2,2] = 1
    z = np.eye(4,dtype=np.float32)[wrong]
    return z,y,groups


class Repeat(unittest.TestCase):
    def test_new_and_all(self):
        z,y,g = fixture()
        result = r.analyze(z,y,g)
        self.assertEqual(result["42"]["pairs"]["3"]["net"],1)
        p = result["43–44"]["pairs"]["3"]
        self.assertEqual((p["each"],p["fixed"],p["spoiled"]),([3,-2],3,2))
        self.assertAlmostEqual(p["delta_pp"],5.)
        self.assertEqual(result["42–44"]["pairs"]["3"]["net"],2)
        self.assertEqual(result["43–44"]["persistent"]["V42B"],0)
        self.assertEqual(result["43–44"]["persistent"]["T1C"],14)
        self.assertAlmostEqual(p["jaccard"],11/16)
        delta = (z[:,1,:,2].argmax(-1)==y).astype(int)-(z[:,0,:,2].argmax(-1)==y)
        self.assertEqual(p["ci95"],intervals(delta[1:],g)[0])
        self.assertEqual(result["42–44"]["pairs"]["3"]["ci95"],intervals(delta,g)[0])
        with self.assertRaises(ValueError):
            r.analyze(z[:2],y,g)

    def test_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(run_id="run",arm="V42B",seed=43,wrapper_sha256=r.digest(r.HERE/"latent_util_repeat.py"),
                          dispatch_sha256=r.digest(r.HERE/"latent_util_dispatch.py"),
                          audit_sha256=r.digest(r.HERE/"latent_util_report.py"),config_sha256="cfg",screen=dict(net=1))
            for k,name in (("launcher","run_on_card"),("gpu_policy","gpu_policy")):
                common[k+"_sha256"] = r.digest(r.REPO/"QwenLogic/RecurStudy"/(name+".py"))
            envs = []
            for i,phase in enumerate(("train","eval")):
                card = dict(physical_index=4,uuid=r.audit.SOURCE_CARDS[4],utc=f"2026-01-01T0{i}:01:00+00:00")
                envs.append(dict(environment=dict(physical_card=card,visible_devices_env=card["uuid"])))
                r.ranks.write(root/f"dispatch_{phase}.json",dict(common,phase=phase,artifact_sha256=phase,
                              card=card,end_utc=f"2026-01-01T0{i}:02:00+00:00"))
            h = {"train.json":"train","eval_dev.json":"eval","config.json":"cfg"}
            self.assertEqual(len(r.dispatch(root,"run",43,*envs,h,dict(net=1))),2)
            with self.assertRaisesRegex(ValueError,"screen"):
                r.dispatch(root,"run",43,*envs,h,dict(net=2))
            h["train.json"] = "bad"
            with self.assertRaisesRegex(ValueError,"artifact"):
                r.dispatch(root,"run",43,*envs,h,dict(net=1))

    def test_publish(self):
        z,y,g = fixture()
        rows = [dict(example_id=str(i),answer=int(k),stem_group=int(g[i])) for i,k in enumerate(y)]
        tm = dict(seconds=1.,peak_gib=2.,ms_per_sample=.3)
        cost = dict(layer_tokens=100,forward_flops=100)
        rec = {a:[dict(arm=a,seed=i,train_card=4,eval_card=4,train_seconds=1.,train_peak_gib=2.,
                        history=[dict(dev=dict(correct=4))]*3,chosen=2,costs=cost,
                        latency={str(k):tm for k in (1,2,3)}) for i in r.SEEDS] for a in r.NAMES}
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,"ROOT",Path(tmp)),patch.object(
                r,"load",return_value=(rows,z,rec,dict(net=1))):
            with self.assertRaisesRegex(ValueError,"Missing"):
                r.build("run")
            for i in [43,44]:
                f = Path(tmp)/f"run/V42B/s{i}/dispatch_eval.json"
                f.parent.mkdir(parents=True)
                f.touch()
            report = r.build("run")
            s = r.read(report.parent/"summary.json")
            self.assertEqual(s["files"]["report.md"],r.digest(report))
            self.assertEqual(s["new"],[43,44])
            with np.load(report.parent/"predictions.npz") as f:
                np.testing.assert_array_equal(f["logits"],z)
            with self.assertRaisesRegex(ValueError,"existing"):
                r.build("run")


if __name__=="__main__":
    unittest.main()
