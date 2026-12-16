"""CPU tiny-Qwen regression tests for specialization training and strict dev replay."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import specialize_train as st
from attention.test_decision import model, dataset, CPU

dt = st.dt


class TrainTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_two_rates_shared_clipping_and_inactive_state(self):
        net = st.Specialized(model(), "S1A")
        state = st.training_state(net, CPU)
        params, master, opt = state
        schedule = st._scheduler(opt, 801)
        self.assertEqual(schedule.base_lrs, [1e-5, 1e-4])
        self.assertEqual([len(g["params"]) for g in opt.param_groups], [len(params)-4, 4])
        self.assertTrue(all(g["weight_decay"] == 0.02 for g in opt.param_groups))
        norms = []
        def record(optimizer, args, kwargs):
            norms.append(torch.stack([p.grad.norm() for p in master]).norm().item())
        with opt.register_step_pre_hook(record):
            for k in (4, 4, 1):
                old = net.adapter_q_B[:, 3].detach().clone()
                _, _, g = st.update(net, dataset(), 0, k, .001, state, schedule)
                self.assertAlmostEqual(schedule.get_last_lr()[1]/schedule.get_last_lr()[0], 10.)
        self.assertEqual(len(norms), 3)
        self.assertLessEqual(max(norms), 1.00001)
        for value in g.values():
            self.assertTrue((value[1:] == 0).all())
        self.assertFalse(torch.equal(old, net.adapter_q_B[:, 3]))  # history/decay still apply
        actual = st.correction_norms(net)
        expected = torch.zeros(4)
        for key in ("q", "v"):
            full = getattr(net, f"adapter_{key}_B") @ getattr(net, f"adapter_{key}_A")
            squared = full.detach().square().sum((0, 2, 3))
            expected += squared
            torch.testing.assert_close(torch.tensor(actual["slot_projection_norm"][key]), squared.sqrt())
        torch.testing.assert_close(torch.tensor(actual["slot_correction_norm"]), expected.sqrt())

    def test_initial_equivalence_and_smoke_reload(self):
        for arm in st.ARMS:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                net = st.Specialized(model(), arm)
                info = {"data_manifest": {}, "environment": {"device": "cpu"}}
                args = Namespace(run_id="u", arm=arm, seed=42, deterministic=False, smoke=True, micro_scale=1.)
                ds = dataset()
                cfg = st.configuration(args, net, info, ds[2])
                meta = st.run_epochs(net, ds, ds, cfg, Path(tmp))
                self.assertEqual(meta["initial_e0_max_diff"], 0)
                self.assertEqual(meta["round_exposures"], [3, 2, 2, 2])
                self.assertEqual(meta["history"][0]["budget_hist"], [0, 1, 0, 0, 2])
                for key in ("slot_grad_max", "slot_delta_max"):
                    for name in st.NAMES:
                        self.assertEqual(len(meta[key][name]), cfg["slots"])
                        self.assertTrue(all(v > 0 for v in meta[key][name]))
                loaded = dt.reload_model(st.Specialized(model(), arm), Path(tmp)/"best.pt")
                self.assertEqual(st.exact(st.probe(net, ds), st.probe(loaded, ds)), 0)

    def test_dev_roundtrip_and_schedule(self):
        rows = [dict(example_id=str(i), answer=i%2) for i in range(4)]
        ds = dataset()
        def provenance(device, spec):
            env = {k: "cpu" for k in ("device", "python", "torch", "transformers", "numpy", "torch_cuda", "torch_hip")}
            return dict(precision=dict(deterministic=torch.are_deterministic_algorithms_enabled()),
                        environment=env, data_manifest={}, source_sha256={}, model_sha256={})
        self.enterContext(patch.dict(st.os.environ))
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.enterContext(patch.object(dt, "provenance", side_effect=provenance))
        self.enterContext(patch.object(dt, "index_rows", return_value=rows))
        self.enterContext(patch.object(dt, "load_tokenizer_and_model", side_effect=lambda *a: (None, model())))
        self.enterContext(patch.object(dt.tr, "load_chinese_splits", return_value=(rows,rows,[])))
        self.enterContext(patch.object(dt, "make_batches", return_value=ds))
        self.enterContext(patch.object(dt, "EXPECTED_UPDATES", 6))
        self.enterContext(patch.object(st, "BASE_PARAMS", sum(p.numel() for p in model().parameters())))
        self.enterContext(patch.object(st, "EXTRA_PARAMS", 10*16*(32+32+32+16)))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.enterContext(patch.object(dt.tr, "ATT_DIR", Path(tmp)))
            for arm in st.ARMS:
                args = Namespace(run_id="u", seed=42, arm=arm, deterministic=True,
                                 micro_scale=1., smoke=False, eval=False, cpu=True)
                meta = st.run(args)
                self.assertEqual(meta["updates"], 6)
                rng, budget_rng = random.Random(42), random.Random(2068)
                for ep in meta["history"]:
                    budgets = [k for _, k in st._epoch_batches(2, rng, budget_rng)]
                    self.assertEqual(ep["budget_hist"], np.bincount(budgets, minlength=5).tolist())
                    self.assertEqual(ep["layer_tokens"], 14*sum(18+10*k for k in budgets))
                args.eval = True
                ev = st.run(args)
                folder = Path(tmp)/"u"/arm/"s42"
                self.assertTrue(ev["repeat_exact"])
                modes = ["repeat", "off"]
                if arm == "S1A":
                    modes += ["first", "last", "swap23", "reverse", "drop1", "drop2", "drop3", "mean"]
                self.assertEqual(ev["interventions"], modes)
                for field, filename in (("train", "train.json"), ("dev", "dev.npz"),
                                        ("interventions", "interventions.npz")):
                    self.assertEqual(ev[field+"_sha256"], dt.tr.sha256_file(folder/filename))
                with np.load(folder/"dev.npz") as dev, np.load(folder/"interventions.npz") as alt:
                    np.testing.assert_array_equal(alt["repeat"], dev["logits"][:, 2])
                    self.assertEqual(set(alt.files), {"gold", "ids", *modes})
                    for mode in modes:
                        self.assertEqual(alt[mode].shape, (4,4))
                        self.assertTrue(np.isfinite(alt[mode]).all())
                    self.assertFalse(np.array_equal(alt["repeat"], alt["off"]))
                self.assertEqual(json.loads((folder/"eval_dev.json").read_text()), ev)
                with self.assertRaises(FileExistsError):
                    st.run(args)


if __name__ == "__main__":
    unittest.main()
