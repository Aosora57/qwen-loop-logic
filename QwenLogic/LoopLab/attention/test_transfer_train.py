"""CPU-only transfer tests. All files are temporary, all Qwen models are tiny."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import transfer_train as tt
from attention.test_decision import model, dataset, CPU

dt = tt.dt


class TransferTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_s3_alignment_and_detached_teacher(self):
        net = tt.backbone(model(), "S3C")
        x, pos, _ = dataset()[0][0]
        rows, last = torch.arange(len(x)), pos[:, -1]
        for k in (2,4):
            logits, states = tt.trajectory(net, x, pos, k)
            self.assertTrue(torch.equal(logits, net(x, pos, k)))
            h, pe, rope = net.prefix(x)
            recorded = []
            for t in range(k):
                h = net.loop_step(h, pe, rope, last, t, k)
                recorded.append(h[rows, last])
            for i, t in enumerate((k//2-1, k-1)):
                self.assertTrue(torch.equal(states[:, i], recorded[t]))
        shallow = torch.tensor([[[1., 0.],[0., 1.]]], requires_grad=True)
        deep = torch.tensor([[[0., 1.],[0., 1.]]], requires_grad=True)
        for arm, expected in (("S3J",0.), ("S3C",.05)):
            aux, stats = tt.consistency(shallow, deep, arm)
            self.assertAlmostEqual(float(aux.detach()), expected)
            self.assertAlmostEqual(float(stats["cosine_distance"].detach()), .5)
            g, teacher = torch.autograd.grad(aux.sum(), (shallow, deep), allow_unused=True)
            self.assertIsNone(teacher)
            self.assertEqual(bool(g.abs().sum() > 0), arm == "S3C")

    def test_s4_masks_and_kl_gradients(self):
        # Confident/right, weak/right, wrong with deep correction, both wrong.
        first = torch.tensor([[4.,0.,0.,0.],[.1,0.,0.,0.],[0.,2.,0.,0.],[0.,3.,0.,0.]], requires_grad=True)
        third = torch.tensor([[0.,2.,0.,0.],[0.,1.,0.,0.],[3.,0.,0.,0.],[0.,0.,2.,0.]], requires_grad=True)
        gold = torch.zeros(4, dtype=torch.long)
        p, q = first.detach().softmax(1), third.detach().softmax(1)
        choices = {"S4J": ([],[]), "S4U": ([0,1,2,3],[]), "S4A": ([0],[]),
                   "S4B": ([],[2]), "S4C": ([0],[2])}
        for arm, (forward, reverse) in choices.items():
            aux, stats = tt.transfer(first, third, gold, arm)
            self.assertEqual(stats["active_1_to_3"].nonzero().flatten().tolist(), forward)
            self.assertEqual(stats["active_3_to_1"].nonzero().flatten().tolist(), reverse)
            expected = ((p[forward] * (p[forward]/q[forward]).log()).sum() +
                        (q[reverse] * (q[reverse]/p[reverse]).log()).sum()) * .1 / 4
            torch.testing.assert_close(aux.mean(), expected)
            g1, g3 = torch.autograd.grad(aux.mean(), (first, third))
            e1, e3 = torch.zeros_like(first), torch.zeros_like(third)
            e1[reverse] = (p[reverse] - q[reverse]) * .1/4
            e3[forward] = (q[forward] - p[forward]) * .1/4
            torch.testing.assert_close(g1, e1)
            torch.testing.assert_close(g3, e3)

    def test_all_arms_independent_prefixes_and_micro_normalization(self):
        ds = dataset()
        x, pos, ix = ds[0][0]
        for arm in tt.ARMS:
            with self.subTest(arm=arm):
                net = tt.backbone(model(), arm)
                state = dt.training_state(net, CPU)
                scheduler = tt._scheduler(state[-1], 801)
                params, master, opt = state
                ref, metrics = tt.objective(net, x, pos, ds[1][ix])
                if arm.endswith("J"):
                    base = sum(tt.loss(net(x, pos, k), ds[1][ix]) for k in net.spec["joint_budgets"]) / 2
                    torch.testing.assert_close(ref, base)
                ref.mean().backward()
                torch.nn.utils.clip_grad_norm_(params, 1.)
                expected = [p.grad.clone() for p in params]
                calls = []
                def capture(*_):
                    calls.append([p.grad.clone() for p in master])
                with opt.register_step_pre_hook(capture), patch.object(net, "prefix", wraps=net.prefix) as prefix:
                    totals, _ = tt.update(net, ds, 0, .001, state, scheduler)
                self.assertEqual(prefix.call_count, 4)
                self.assertEqual((len(calls),scheduler.last_epoch), (1,1))
                for value, want in zip(calls[0], expected, strict=True):
                    torch.testing.assert_close(value, want, atol=3e-6, rtol=3e-5)
                for key, value in metrics.items():
                    self.assertAlmostEqual(float(value.detach().double().sum()), float(totals[key]), places=5)

    def test_cli_roundtrip(self):
        rows = [dict(example_id=str(i),answer=i%2) for i in range(4)]
        ds = dataset()
        def info(device, spec):
            env = {k: "cpu" for k in ("device", "python", "torch", "transformers", "numpy", "torch_cuda", "torch_hip")}
            return dict(precision=dict(deterministic=torch.are_deterministic_algorithms_enabled()),
                        environment=env, data_manifest={}, source_sha256={}, model_sha256={})
        self.enterContext(patch.dict(tt.os.environ))
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.enterContext(patch.object(dt, "provenance", side_effect=info))
        self.enterContext(patch.object(dt, "index_rows", return_value=rows))
        self.enterContext(patch.object(dt, "load_tokenizer_and_model", side_effect=lambda *a: (None, model())))
        self.enterContext(patch.object(dt.tr, "load_chinese_splits", return_value=(rows,rows,[])))
        self.enterContext(patch.object(dt, "make_batches", return_value=ds))
        self.enterContext(patch.object(dt, "EXPECTED_UPDATES", 6))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.enterContext(patch.object(dt.tr, "ATT_DIR", Path(tmp)))
            for arm in ("S3C","S4C"):
                args = Namespace(run_id="u", seed=42, arm=arm, deterministic=True,
                                 micro_scale=1., smoke=False, eval=False, cpu=True)
                meta = tt.run(args)
                path = Path(tmp)/"u"/arm/"s42"
                cfg = json.loads((path/"config.json").read_text())
                ks = [2,4] if arm == "S3C" else [1,3]
                self.assertEqual(cfg["hyperparameters"]["microbatch_token_budget"],
                                 1800 if arm == "S3C" else 2350)
                self.assertEqual(meta["selection_k"], ks[-1])
                for ep in meta["history"]:
                    self.assertEqual(ep["budget_hist"], np.bincount(ks*2, minlength=5).tolist())
                    self.assertEqual(ep["layer_tokens"], 28*sum(18 + 10*k for k in ks))
                    self.assertEqual(ep["aux"]["n"], 4)
                    self.assertAlmostEqual(ep["loss"], ep["aux"]["base_loss"] + ep["aux"]["weighted_aux_loss"])
                args.eval = True
                ev = tt.run(args)
                self.assertEqual(ev["budgets"], [1,2,3,4])
                self.assertEqual(ev["train_sha256"], dt.tr.sha256_file(path/"train.json"))
                self.assertEqual(ev["dev_sha256"], dt.tr.sha256_file(path/"dev.npz"))
                with self.assertRaises(FileExistsError):
                    tt.run(args)
                args.eval, args.smoke, args.run_id = False, True, "smoke"
                smoke = tt.run(args)
                self.assertEqual(smoke["reload_max_diff"], 0)
                args.eval, args.smoke = True, False
                with self.assertRaises(ValueError):
                    tt.run(args)


if __name__ == "__main__":
    unittest.main()
