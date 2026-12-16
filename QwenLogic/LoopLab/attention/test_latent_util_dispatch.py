"""Synthetic inventories and temporary artifacts only."""
from argparse import Namespace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_util_dispatch as d

UUID = "GPU-11223344-5566-7788-9900-aabbccddeeff"


class DispatchTests(unittest.TestCase):
    def test_pin(self):
        with patch.object(d.gpu_policy.select,"active",True,create=True),patch.dict(
                d.os.environ,CUDA_VISIBLE_DEVICES=UUID),patch.object(d.subprocess,"check_output") as query:
            for i in range(4,8):
                query.return_value = f"{i}, {UUID}, 20240"
                self.assertEqual(d.card()["physical_index"],i)
            for text in (f"3,{UUID},1",f"8,{UUID},1","",f"4,{UUID},1\n5,{UUID},2",
                         f"4,{UUID},1\n4,{UUID[:-1]}0,2"):
                query.return_value = text
                with self.assertRaises((ValueError,RuntimeError)):
                    d.card()
            for mask in ("", "4", UUID+","+UUID):
                with patch.dict(d.os.environ,CUDA_VISIBLE_DEVICES=mask),self.assertRaises(ValueError):
                    d.card()
            with patch.object(d.gpu_policy.select,"active",False),self.assertRaises(ValueError):
                d.card()

    def test_old_train_new_eval(self):
        with TemporaryDirectory() as tmp,patch.object(d.train.dt.tr,"ATT_DIR",Path(tmp)),patch.dict(
                d.os.environ,CUDA_VISIBLE_DEVICES=UUID),patch.object(d.gpu_policy.select,"active",True,create=True),patch.object(
                d.subprocess,"check_output",return_value=f"7,{UUID},18888"):
            args = Namespace(arm="V41T",seed=42,micro_scale=1.,deterministic=True,checkpoint=True,
                             eval=True,smoke=False,run_id="demo")
            out = d.train.dt.tr.run_dir("demo","V41T",42)
            out.mkdir(parents=True)
            original = '{"environment":{"physical_card":{"physical_index":3}}}'
            (out/"config.json").write_text(original)
            module = d.train.runner(True)
            old_card = d.train.base.card
            def replay(a):
                self.assertIs(module.card,d.card)
                env = dict(physical_card=module.card(),visible_devices_env=UUID)
                (out/"eval_dev.json").write_text(json.dumps(dict(environment=env)))
            module.run = replay
            with patch.object(d.train,"runner",return_value=module):
                d.run(args)
                with self.assertRaises(ValueError):
                    d.run(args)
            record = json.loads((out/"dispatch_eval.json").read_text())
            self.assertEqual(record["card"]["physical_index"],7)
            self.assertEqual(record["artifact_sha256"],d.sha(out/"eval_dev.json"))
            self.assertEqual((out/"config.json").read_text(),original)
            self.assertIs(d.train.base.card,old_card)


if __name__=="__main__":
    unittest.main()
