"""S6 CPU checks with a temporary frozen archive and tiny tied Qwen."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import momentum_train as mt
from attention.test_decision import model, dataset

dt = mt.dt


class MomentumTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.ds = dataset()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_fixed_windows_and_gradients(self):
        x, pos, _ = self.ds[0][0]
        b0 = dt.Decision(model(), "B0")
        for arm, start, beta in (("S6E", 6, 0.), ("S6H", 6, .5), ("S6M", 12, 0.)):
            net = mt.backbone(model(), arm)
            self.assertEqual(net.window["beta"], beta)
            self.assertEqual(set(net.state_dict()), set(b0.state_dict()))
            self.assertTrue(torch.equal(net(x, pos, 1), b0(x, pos, 1)))
            with patch.object(net, "segment", wraps=net.segment) as segment:
                net(x, pos, 2).sum().backward()
                self.assertEqual([a.args[1:3] for a in segment.call_args_list],
                                 [(0, start), (start, start+4), (start, start+4), (start+4, 28)])
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def reference(self, arm, info):
        net = mt.backbone(model(), arm)
        with torch.no_grad():
            net.base.lm_head.weight[32:36].zero_()
        path = self.tmp/"b0.pt"
        dt.tr.save_state(net, path)
        logits = [dt.predict(net, self.ds, k)[0].numpy() for k in (1, 2)]
        return dict(name=mt.NAMES[arm]), path, self.ds[1].numpy(), logits

    def test_fail_closed(self):
        ref = self.reference("S6H", {})
        for k in (1, 2):
            ref[-1][k-1][0, 0] = 1e-7
            with self.assertRaisesRegex(ValueError, f"K{k} logits"):
                mt.replay(mt.backbone(model(), "S6H"), self.ds, ref)
            ref[-1][k-1][0, 0] = 0
        with patch.object(mt, "sha", return_value="bad"):
            with self.assertRaisesRegex(ValueError, "archive changed"):
                mt.reference("S6H", {})

    def test_training_eval_and_smoke(self):
        rows = [dict(example_id=str(i), answer=i%2) for i in range(4)]
        def info(device, spec):
            env = {k: "cpu" for k in ("device", "python", "torch", "transformers", "numpy", "torch_cuda", "torch_hip")}
            return dict(precision={}, environment=env, data_manifest={}, source_sha256={}, model_sha256={})
        self.enterContext(patch.dict(mt.os.environ))
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.enterContext(patch.object(mt, "reference", side_effect=self.reference))
        self.enterContext(patch.object(dt.tr, "ATT_DIR", self.tmp))
        self.enterContext(patch.object(dt, "provenance", side_effect=info))
        self.enterContext(patch.object(dt, "index_rows", return_value=rows))
        self.enterContext(patch.object(dt, "load_tokenizer_and_model", side_effect=lambda *a: (None, model())))
        self.enterContext(patch.object(dt.tr, "load_chinese_splits", return_value=(rows, rows, [])))
        self.enterContext(patch.object(dt, "make_batches", return_value=self.ds))
        self.enterContext(patch.object(dt, "EXPECTED_UPDATES", 6))
        for arm in mt.ARMS:
            args = Namespace(run_id="u", seed=42, arm=arm, deterministic=True,
                             micro_scale=1., smoke=False, eval=False, cpu=True)
            meta = mt.run(args)
            path = self.tmp/"u"/arm/"s42"
            cfg = mt.read(path/"config.json")
            self.assertEqual(cfg["hyperparameters"]["budget_sampling"], "fixed K2")
            self.assertEqual((meta["selection_k"], meta["updates"]), (2, 6))
            for ep in meta["history"]:
                self.assertEqual(ep["budget_hist"], [0, 0, 2, 0, 0])
                self.assertEqual(ep["layer_tokens"], 28 * 32)
            args.eval = True
            ev = mt.run(args)
            self.assertEqual(ev["budgets"], [1, 2])
            self.assertEqual(ev["cross_sha256"], mt.sha(path/"cross.npz"))
            self.assertEqual(ev["dev_sha256"], mt.sha(path/"dev.npz"))
            method = "euler" if arm == "S6H" else "heavy_ball"
            self.assertEqual(ev["cross_method"], method)
            net = dt.reload_model(mt.backbone(model(), arm), path/"best.pt")
            self.assertGreater(float(net.base.lm_head.weight[32:36].detach().abs().max()), .001)
            net.window = mt.WINDOWS[f"w4_{net.window['position']}_{method}"]
            with np.load(path/"cross.npz") as cross:
                np.testing.assert_array_equal(cross["logits"], dt.predict(net, self.ds, 2)[0].numpy())
            with self.assertRaises(FileExistsError):
                mt.run(args)
        args.eval, args.smoke, args.run_id = False, True, "smoke"
        self.assertEqual(mt.run(args)["reload_max_diff"], 0.)
        args.eval, args.smoke = True, False
        with self.assertRaises(ValueError):
            mt.run(args)


if __name__ == "__main__":
    unittest.main()
