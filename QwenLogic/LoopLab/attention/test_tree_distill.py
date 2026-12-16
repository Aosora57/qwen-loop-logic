"""No GPU, network or persistent artifacts."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import tree_distill as s
from attention.test_decision import model, dataset, CPU


class DistillTest(unittest.TestCase):
    def test_averages_probabilities_in_content_order(self):
        z = np.arange(32).reshape(2,4,4).astype(np.float32)
        z[0,1,2] = 1000
        keep = np.array([True, False])
        content = np.take_along_axis(z, s.perm.ORDERS.argsort(1)[None], axis=2)
        p = s.teacher_targets(z, keep)
        expected = torch.tensor(content[0]).double().softmax(-1).mean(0).float()
        torch.testing.assert_close(torch.from_numpy(p[0]), expected)
        self.assertFalse(p[1].any())
        self.assertFalse(np.allclose(p[0], torch.tensor(content[0]).mean(0).softmax(-1)))
        z[1,1,3] = np.nan
        with self.assertRaises(ValueError):
            s.teacher_targets(z, keep)

    def test_risk_gradient_and_teacher_weight(self):
        z = torch.randn(2, 4, requires_grad=True)
        y = torch.tensor([1, 3])
        target = torch.tensor([[.1, .1, .2, .6], [0., 0., 0., 0.]])
        got = s.objective(z, y, target)
        expected = s.loss(z, y)
        self.assertEqual(got[1].item(), expected[1].item())
        grad = torch.autograd.grad(got.sum(), z)[0] - torch.autograd.grad(expected.sum(), z)[0]
        torch.testing.assert_close(grad[0], .2 * (z[0].softmax(-1) - target[0]))
        self.assertFalse(grad[1].any())

    def test_smoke_reload(self):
        torch.set_num_threads(1)
        net = s.Decision(model(), "R2C")
        cfg = s.dt.configuration(SimpleNamespace(run_id="test", arm="S5", seed=42, smoke=True,
            micro_scale=1., deterministic=True), net, dict(environment=dict(device="cpu"), data_manifest={}), 26)
        cfg["distillation"] = {}
        with TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            ds = dataset()
            meta = s.train(net, ds, ds, torch.full((4,4), .25), cfg, Path(d))
            fresh = s.dt.reload_model(s.Decision(model(), "R2C"), Path(d)/"best.pt")
            self.assertTrue(torch.equal(s.dt.predict(net, ds, 1)[0], s.dt.predict(fresh, ds, 1)[0]))
            self.assertEqual(meta["updates"], 2)
            self.assertTrue(all(v > 0 for v in meta["new_param_delta"].values()))

    def test_independent_eval_and_neutral_rotations(self):
        rows = [dict(example_id=str(i), text="题干", question="题目", answer=i,
                     options=["甲","乙","丙","丁"], stem_group=i) for i in range(2)]
        args = SimpleNamespace(run_id="train", arm="S5", seed=42, deterministic=True,
                               smoke=False, micro_scale=1.)
        net, ds = s.Decision(model(), "R2C"), dataset(1)
        env = dict.fromkeys(("device","python","torch","transformers","numpy","torch_cuda","torch_hip"), "cpu")
        info = dict(environment=env, data_manifest={}, precision={}, source_sha256={}, model_sha256={})
        cfg = s.dt.configuration(args, net, info, ds[2])
        cfg["distillation"] = {}
        with TemporaryDirectory() as d, redirect_stdout(io.StringIO()), \
             patch.object(s.dt.tr, "ATT_DIR", Path(d)), patch.object(s.dt, "check_dev", return_value=rows), \
             patch.object(s.dt.tr, "env_info", return_value=env), patch.object(s.dt,"make_batches",return_value=ds):
            folder = s.new_folder("train","S5",42)
            s.write(folder/"config.json", cfg)
            s.dt.tr.save_state(net, folder/"best.pt")
            meta = dict(**vars(args), distillation={}, gate_path="P0", short=False, selection_k=1,
                        updates=801, checkpoint_sha256=s.sha(folder/"best.pt"), config_sha256=s.sha(folder/"config.json"))
            s.write(folder/"train.json", meta)
            s.verified_student("train",42,{},info)
            ev = s.dt.evaluate(args, folder, info, net, rows, ds)
            ev.update(distillation={}, train_sha256=s.sha(folder/"train.json"), dev_sha256=s.sha(folder/"dev.npz"))
            s.dt.tr.save_json(folder/"eval_dev.json", ev)
            args.source_run, args.run_id = "train", "rotate"
            summary = s.rotate(args, folder, cfg, meta, net, rows, None, CPU)
            self.assertTrue(summary["original_exact"])
            self.assertEqual(summary["metrics"]["n"], 2)
            (folder/"dev.npz").write_bytes(b"bad scores")
            with self.assertRaisesRegex(ValueError,"dev_sha256"):
                s.rotate(args, folder, cfg, meta, net, rows, None, CPU)

    def test_cache_alignment_duplicate_ids(self):
        rows = [dict(example_id=13276, text="题干", question=q, answer=0, options=["甲","乙","丙","丁"])
                for q in ("一","二")]
        args = SimpleNamespace(run_id="cache", source_run="old", seed=42)
        def batches(rs, *_):
            bs, _, nt = dataset(1)
            return bs, torch.tensor([r["answer"] for r in rs]), nt
        with TemporaryDirectory() as d, redirect_stdout(io.StringIO()), \
             patch.object(s.dt.tr, "ATT_DIR", Path(d)), patch.object(s, "source_files", return_value=(Path(d),{},{})), \
             patch.object(s.dt, "_check_provenance"), patch.object(s.dt, "provenance", return_value={}), \
             patch.object(s.dt, "load_tokenizer_and_model", return_value=(None,model())), \
             patch.object(s.dt, "reload_model", side_effect=lambda m,_: m), patch.object(s.dt,"make_batches",batches):
            s.build_cache(args, CPU, rows)
            p, link, _ = s.load_cache("cache","old",42,rows)
            np.testing.assert_allclose(p.sum(1), 1.)
            self.assertEqual(link["kept"], 2)
            with self.assertRaisesRegex(ValueError,"row_sha256"):
                s.load_cache("cache","old",42,rows[::-1])
            with self.assertRaises(ValueError):
                s.build_cache(args, CPU, rows)
            (Path(d)/"cache/B0/s42/teacher.npz").write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError,"cache_sha256"):
                s.load_cache("cache","old",42,rows)


if __name__ == "__main__":
    unittest.main()
