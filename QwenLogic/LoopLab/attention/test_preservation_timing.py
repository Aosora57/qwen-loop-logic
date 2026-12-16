"""CPU-only synthetic tests. No project artifacts, nvidia-smi or GPU are used."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import preservation_timing as pt
from attention.test_decision import model, dataset


class TimingTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(pt.dt.tr, "ATT_DIR", self.root))
        self.index = self.root/"index.csv"
        self.index.write_text("synthetic")
        self.enterContext(patch.object(pt.dt.tr, "EVAL_INDEX", self.index))

    def test_gpu_guard(self):
        uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        with patch.dict(pt.os.environ, CUDA_VISIBLE_DEVICES=uuid), \
                patch.object(pt.gpu_policy.select, "active", True, create=True), \
                patch.object(pt.subprocess, "check_output") as query:
            for index in (3, 4):
                query.return_value = f"{index}, {uuid}, 32000"
                self.assertEqual(pt.card()["physical_index"], index)
            for bad in (f"2,{uuid},32000", f"4,{uuid[:-1]}0,32000", "", "4,missing"):
                query.return_value = bad
                with self.assertRaises(ValueError):
                    pt.card()

    def test_no_overwrite(self):
        pt.destination("new", 42).mkdir()
        with self.assertRaises(FileExistsError):
            pt.destination("new", 42)
        for run, seed in (("new",43), ("../x",42), ("t401",42), ("decision01",42)):
            with self.assertRaises(ValueError):
                pt.destination(run, seed)

    def test_all_models_replay(self):
        lm = model()
        ds = dataset(1)
        records = {}
        for arm, (run, source_arm) in pt.SOURCES.items():
            net = pt.model(lm, arm).requires_grad_(False)
            obs = {k: pt.dt.predict(net, ds, k)[0].numpy() for k in net.spec["budgets"]}
            with patch.object(pt, "BATCHES", 1), patch.object(pt.dt, "predict", wraps=pt.dt.predict) as predict:
                data = pt.measure(net, ds, obs, arm)
            self.assertEqual(net.spec["selection_budget"], 3 if arm.startswith("T1")
                             else 1 if arm in ("B0","T2A") else 2)
            ks = list(range(1, net.spec["selection_budget"]+1))
            self.assertEqual([call.args[2] for call in predict.call_args_list], ks+ks[::-1])
            self.assertTrue(all(call.kwargs["timed"] for call in predict.call_args_list))
            for k in ks:
                depth = 28+(k-1)*(10 if arm in ("T1A","T1B") else 4)
                self.assertEqual(data[str(k)]["layer_tokens"], 14*depth)
                self.assertEqual(len(data[str(k)]["samples"]), 2)
            records[arm] = dict(run_id="u", source_run=run, source_arm=source_arm, latency=data,
                                card=dict(physical_index=4, uuid="mock"), environment=dict(gpu=dict(name="mock")),
                                start_utc="start", end_utc="finish")
        self.assertIn("transfer01/S4A|K3|是", pt.render(records))
        self.assertIn("t401/T4P|K2|是", pt.render(records))
        obs[1][0, 0] += .01
        with patch.object(pt, "BATCHES", 1), self.assertRaisesRegex(ValueError, "replay mismatch"):
            pt.measure(net, ds, obs, arm)

    def test_source_checks(self):
        folder = self.root/"decision01"/"B0"/"s42"
        folder.mkdir(parents=True)
        index = [dict(example_id=str(i), answer=i%2) for i in range(2)]
        spec = pt.dt.ARMS["B0"]
        env = {k: "cpu" for k in ("device","python","torch","transformers","numpy","torch_cuda","torch_hip")}
        info = dict(environment=env, precision={}, model_sha256={}, source_sha256={})
        common = dict(run_id="decision01", seed=42, arm="B0", deterministic=True, head="letter")
        cfg = dict(common, **spec, **info, arm_spec=spec, gate_path="P0", smoke=False, short=False,
                   mode="causal", data=dict(manifest={}))
        (folder/"config.json").write_text(json.dumps(cfg))
        net = pt.model(model(), "B0")
        pt.dt.tr.save_state(net, folder/"best.pt")
        identity = dict(common, config_sha256=pt.sha(folder/"config.json"), checkpoint_sha256=pt.sha(folder/"best.pt"))
        train = dict(identity, selection_k=1, updates=801, chosen=1, history=[dict(selected=True)],
                     gate_path="P0", short=False, smoke=False)
        (folder/"train.json").write_text(json.dumps(train))
        ev = dict(identity, **info, n=2, split="dev", budgets=[1], eval_index_sha256=pt.sha(self.index),
                  validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=[1]))
        (folder/"eval_dev.json").write_text(json.dumps(ev))
        z = np.zeros((2, 1, 4), dtype=np.float32)
        np.savez(folder/"dev.npz", ids=["0","1"], gold=[0,1], logits=z)
        args = ("B0", 42, spec, index, dict(info, data_manifest={}), None)
        ckpt, expected, _ = pt.archive(*args)
        pt.dt.reload_model(net, ckpt)
        np.testing.assert_array_equal(expected[1], z[:,0])
        np.savez(folder/"dev.npz", ids=["1","0"], gold=[0,1], logits=z)
        with self.assertRaises(ValueError):
            pt.archive(*args)
        ckpt.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "best.pt"):
            pt.archive(*args)


if __name__ == "__main__":
    unittest.main()
