"""CPU-only synthetic seed-screen and dispatch checks."""
from argparse import Namespace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_util_repeat as r


def args(**changes):
    return Namespace(**dict(dict(run_id="tiny",arm="V42B",seed=43,micro_scale=1.,
                                 deterministic=True,checkpoint=True,smoke=False,eval=False),**changes))


class RepeatTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(r.train.dt.tr,"ATT_DIR",self.root))
        self.enterContext(patch.object(r.audit,"INDEX",self.root/"index"))
        r.audit.INDEX.write_text("synthetic")

    def fixture(self,count=1021,flip=False):
        n = 1562
        ids = np.arange(n).astype(str)
        gold = np.arange(n)%4
        rows = [dict(example_id=i,answer=int(y)) for i,y in zip(ids,gold)]
        values,refs = {},{}
        for name,run,hits in [("T1C","t101",1020),("V42B",r.SOURCE,count)]:
            out = r.train.dt.tr.run_dir(run,name,42)
            out.mkdir(exist_ok=True,parents=True)
            z = np.zeros((n,3,4),np.float32)
            z[:,2] = np.eye(4)[(gold+(np.arange(n)>=hits))%4]
            values[name+"@3"] = z[:,2]
            np.savez(out/"dev.npz",ids=ids[::-1] if flip and name=="V42B" else ids,gold=gold,logits=z)
            for f in ("config.json","best.pt","train.json"):
                (out/f).write_text("fixture")
            ev = dict(seed=42,split="dev",budgets=[1,2,3],eval_index_sha256=r.sha(r.audit.INDEX),
                      checkpoint_sha256=r.sha(out/"best.pt"),config_sha256=r.sha(out/"config.json"),
                      dev_sha256=r.sha(out/"dev.npz"),train_sha256=r.sha(out/"train.json"))
            (out/"eval_dev.json").write_text(json.dumps(ev))
            refs[name] = dict(arm=name,run_id=run,history=[dict(dev=dict(correct=hits))],chosen=1,
                              sha256={p.name:r.sha(p) for p in out.iterdir()})
        return rows,values,refs

    def test_recount_and_integrity(self):
        with patch.object(r.audit,"load",return_value=self.fixture()):
            self.assertEqual(r.screen()["net"],1)
            (self.root/r.SOURCE/"V42B/s42/best.pt").write_text("changed")
            with self.assertRaisesRegex(ValueError,"artifact changed"):
                r.screen()
        for count,flip in ((1020,False),(1019,False),(1021,True)):
            with patch.object(r.audit,"load",return_value=self.fixture(count,flip)),self.assertRaises(ValueError):
                r.screen()

    def test_no_launch(self):
        with patch.object(r.train,"runner") as factory,patch.object(r,"screen",side_effect=ValueError("negative")) as gate:
            for change in (dict(arm="V41A"),dict(seed=42),dict(seed=45),dict(smoke=True,eval=True),
                           dict(deterministic=False),dict(checkpoint=False),dict(micro_scale=.9)):
                with self.assertRaises(ValueError):
                    r.run(args(**change))
            gate.assert_not_called()
            with self.assertRaisesRegex(ValueError,"negative"):
                r.run(args())
            factory.assert_not_called()

    def test_manual_phases(self):
        uuid = r.audit.SOURCE_CARDS[6]
        card = dict(uuid=uuid,physical_index=6)
        env = dict(visible_devices_env=uuid,physical_card=card)
        calls = []
        def runner(flag):
            self.assertTrue(flag)
            def run(a):
                self.assertEqual(module.card(),card)
                calls.append((a.seed,a.eval,a.smoke))
                path = r.train.dt.tr.run_dir(a.run_id,a.arm,a.seed)
                if not a.eval:
                    path.mkdir(parents=True)
                    (path/"config.json").write_text(json.dumps(dict(environment=env)))
                    (path/"train.json").write_text("{}")
                else:
                    (path/"eval_dev.json").write_text(json.dumps(dict(environment=env)))
            module = Namespace(run=run)
            return module
        with patch.object(r.dispatch,"card",return_value=card),patch.object(r.train,"runner",side_effect=runner),patch.dict(
                r.os.environ,CUDA_VISIBLE_DEVICES=uuid),patch.object(r,"screen",return_value=dict(net=1)):
            r.run(args())
            self.assertEqual(calls,[(43,False,False)])
            with self.assertRaises(ValueError):
                r.run(args())
            r.run(args(eval=True))
            self.assertEqual(r.audit.read(self.root/"tiny/V42B/s43/dispatch_eval.json")["screen"]["net"],1)
            r.run(args(seed=44,smoke=True))
            with self.assertRaises(ValueError):
                r.run(args(seed=44,eval=True))
            self.assertEqual(len(calls),3)


if __name__=="__main__":
    unittest.main()
