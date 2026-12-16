"""T1 CPU tests, with tiny tied models and temporary scratch files."""
from argparse import Namespace
from contextlib import redirect_stdout, ExitStack
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import short_joint as sj
from attention.test_decision import model, dataset

dt = sj.dt


class ShortJointTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_single_and_window(self):
        x, pos, _ = dataset()[0][0]
        net = sj.ShortJoint(model().bfloat16(), "T1C")
        baseline = dt.Decision(net.base, "B0")
        self.assertEqual(set(net.state_dict()), set(baseline.state_dict()))
        self.assertTrue(torch.equal(net(x, pos, 1), baseline(x, pos, 1)))
        for k in (1, 2, 3):
            visits = []
            with ExitStack() as stack:
                for i, layer in enumerate(net.base.model.layers):
                    stack.enter_context(layer.register_forward_hook(lambda m, a, z, i=i: visits.append(i)))
                actual = net(x, pos, k)
            self.assertEqual(visits, list(range(6))+list(range(6, 10))*k+list(range(10, 28)))
            h, pe, rope = net.prefix(x)
            for _ in range(k):
                q = net.segment(h, 6, 10, pe, rope)
                h = q if k == 1 else torch.lerp(h.float(), q.float(), 1./k).bfloat16()
            self.assertTrue(torch.equal(actual, net.decode(h, pos[:, -1], pe, rope)))
        with self.assertRaises(ValueError):
            net(x, pos, 4)

    def test_joint_objective(self):
        ds = dataset()
        x, pos, ix = ds[0][0]
        for arm, objective in (("T1C", "S4J"), ("T1D", "S4A")):
            net = sj.ShortJoint(model(), arm)
            with patch.object(net, "prefix", wraps=net.prefix) as prefix, \
                    patch.object(sj.transfer, "transfer", wraps=sj.transfer.transfer) as transfer:
                loss, stats = sj.transfer.objective(net, x, pos, ds[1][ix])
            self.assertEqual(prefix.call_count, 2)
            self.assertEqual(transfer.call_args.args[-1], objective)
            self.assertIn("kl_1_to_3", stats)
            self.assertIn("kl_3_to_1", stats)
            loss.mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_roundtrip(self):
        ds = dataset()
        rows = [dict(example_id=str(i), answer=i%2) for i in range(4)]
        def info(device, spec):
            env = {k: "cpu" for k in ("device", "python", "torch", "transformers", "numpy", "torch_cuda", "torch_hip")}
            return dict(precision={}, environment=env, data_manifest={}, source_sha256={}, model_sha256={})
        self.enterContext(patch.dict(sj.os.environ))
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.enterContext(patch.object(dt, "provenance", side_effect=info))
        self.enterContext(patch.object(dt, "index_rows", return_value=rows))
        self.enterContext(patch.object(dt, "load_tokenizer_and_model", side_effect=lambda *a: (None, model())))
        self.enterContext(patch.object(dt.tr, "load_chinese_splits", return_value=(rows, rows, [])))
        self.enterContext(patch.object(dt, "make_batches", return_value=ds))
        self.enterContext(patch.object(dt, "EXPECTED_UPDATES", 6))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.enterContext(patch.object(dt.tr, "ATT_DIR", Path(tmp)))
            for arm in sj.ARMS:
                args = Namespace(run_id="u", seed=42, arm=arm, deterministic=True,
                                 micro_scale=1., smoke=False, eval=False, cpu=True)
                meta = sj.run(args)
                path = Path(tmp)/"u"/arm/"s42"
                cfg = json.loads((path/"config.json").read_text())
                self.assertEqual(cfg["hyperparameters"]["microbatch_token_budget"], 2350)
                self.assertEqual(cfg["arm"], arm)
                self.assertEqual(cfg["joint_budgets"], [1, 3])
                self.assertEqual(meta["selection_k"], 3)
                self.assertEqual(meta["layer_tokens"], 3*28*64)
                for ep in meta["history"]:
                    self.assertEqual(ep["budget_hist"], [0, 2, 0, 2, 0])
                    self.assertEqual(ep["layer_tokens"], 28*64)
                args.eval = True
                ev = sj.run(args)
                self.assertTrue(ev["exact_k1"])
                self.assertEqual(ev["budgets"], [1, 2, 3])
                self.assertEqual(ev["train_sha256"], dt.tr.sha256_file(path/"train.json"))
                with self.assertRaises(FileExistsError):
                    sj.run(args)
                args.eval, args.smoke, args.run_id = False, True, "smoke"
                smoke = sj.run(args)
                self.assertEqual(smoke["reload_max_diff"], 0)
                self.assertTrue(smoke["exact_k1"])
                args.eval, args.smoke = True, False
                with self.assertRaises(ValueError):
                    sj.run(args)


if __name__ == "__main__":
    unittest.main()
