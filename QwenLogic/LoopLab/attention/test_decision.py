"""CPU regression tests for decision heads, schedules and saved artifacts."""
import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import decision as d, decision_train as dt
import attention_train as tr
from attention_model import AttentionDamped
from common import loss
from test_attention import tiny_lm

CPU = torch.device("cpu")


def model():
    lm = tiny_lm(7)
    lm.config.tie_word_embeddings = True
    lm.lm_head.weight = lm.model.embed_tokens.weight
    return lm


def dataset(n=2):
    x = torch.tensor([[17, 18, 19, 20, 21, 22, 23], [31, 33, 34, 35, 36, 37, 0]])
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [0, 0, 1, 2, 3, 4, 5]])
    return [(x, pos, torch.arange(2 * i, 2 * i + 2)) for i in range(n)], torch.tensor([0, 1] * n), 13 * n


class DecisionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_original_letter_forward_and_update(self):
        ds = dataset()
        x, pos, ix = ds[0][0]
        for arm, k in (("B0", 1), ("E0", 3)):
            a = d.Decision(model(), arm)
            b = AttentionDamped(model(), arm, gate_path="P0")
            self.assertTrue(torch.equal(a(x, pos, k), b(x, pos[:, -1], k)))
            sa = dt.training_state(a, CPU)
            sb = dt.training_state(b, CPU)
            dt.update(a, ds, 0, 3, 0.01, sa, tr._scheduler(sa[-1], 801))
            tr._micro_update(b, [(x, pos[:, -1], ix)], ds[1], 0, k, 3, tr._micro_size(x, 3, 0.01),
                             CPU, *sb, tr._scheduler(sb[-1], 801))
            for u, v in zip(a.parameters(), b.parameters(), strict=True):
                self.assertTrue(torch.equal(u, v))
            self.assertEqual(set(a.state_dict()), set(b.state_dict()))

    def test_readouts_and_permutation(self):
        question = torch.randn(3, 32)
        options = torch.randn(3, 4, 32)
        letters = torch.randn(3, 4)
        order = [2, 1, 3, 0]
        for kind in ("dot", "cosine", "residual"):
            head = d.OptionHead(32, kind)
            z = head(question, options, letters)
            q, keys = head.query(question)[:, None], head.key(options)
            expected = (q * keys).sum(-1) / math.sqrt(256)
            if kind == "cosine":
                expected = 10 * (F.normalize(q, dim=-1) * F.normalize(keys, dim=-1)).sum(-1)
            if kind == "residual":
                expected = letters + 0.1 * expected
            torch.testing.assert_close(z, expected)
            torch.testing.assert_close(head(question, options[:, order], letters[:, order]), z[:, order])

    def test_extract_positions(self):
        seq = [([1, 2, 3, 4, 5, 6], [0, 0, 1, 2, 3, 4, 5]),
               ([1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6])]
        with mock.patch.object(d.extract, "prepare", return_value=seq):
            bs, _, nt = d.make_batches([dict(answer=0)] * 2, None, CPU)
        x, pos, _ = bs[0]
        self.assertEqual(nt, 13)
        self.assertEqual(x[0, -1], 0)
        net = d.Decision(model(), "R1A")
        with torch.no_grad():
            h = net.base.model(input_ids=x, use_cache=False).last_hidden_state
            ze = net.head(h[torch.arange(2), pos[:, 6]], h[torch.arange(2)[:, None], pos[:, 2:6]])
            torch.testing.assert_close(net(x, pos), ze)

    def test_ranking_and_joint_gradients(self):
        z = torch.tensor([[2., 0., 7., 6.], [4., 2., 3., 0.]])
        y = torch.tensor([2, 1])
        torch.testing.assert_close(d.objective(z, y, 0.1), loss(z, y) + 0.1 * F.softplus(torch.tensor([-1., 2.])))
        net = d.Decision(model(), "R3B")
        ds = dataset()
        x, pos, _ = ds[0][0]
        params, master, opt = dt.training_state(net, CPU)
        schedule = tr._scheduler(opt, 801)
        ref = sum(loss(net(x, pos, k), ds[1][:2]).mean() / 2 for k in (1, 3))
        ref.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        expected = [p.grad.clone() for p in params]
        calls = []
        def capture(optimizer, args, kwargs):
            calls.append([p.grad.clone() for p in master])
        with opt.register_step_pre_hook(capture):
            val, _, _, ks = dt.update(net, ds, 0, 4, 0.001, (params, master, opt), schedule)
        self.assertAlmostEqual(val / 2, ref.item(), places=5)
        self.assertEqual(ks, [1, 3])
        self.assertEqual((len(calls), schedule.last_epoch), (1, 1))
        for got, want in zip(calls[0], expected, strict=True):
            torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)

    def test_smoke_heads_ties_and_cost(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for arm in ("R1A", "R1BL", "R1C", "R3A", "R3B"):
                net = d.Decision(model(), arm)
                info = {"data_manifest": {}, "environment": {"device": "cpu"}}
                args = argparse.Namespace(run_id="unit", seed=42, arm=arm, smoke=True,
                                          micro_scale=1., deterministic=False)
                cfg = dt.configuration(args, net, info, 26)
                ds = dataset()
                meta = dt.run_epochs(net, ds, ds, cfg, Path(tmp))
                self.assertEqual(meta["updates"], 2)
                if net.head is not None:
                    self.assertTrue(all(meta["new_param_delta"][n] > 0 for n in cfg["new_param_names"]))
                if arm == "R3B":
                    self.assertEqual(meta["layer_tokens"], 2 * 14 * (28 + 48))
                other = dt.reload_model(d.Decision(model(), arm), Path(tmp) / "best.pt")
                for k in net.spec["budgets"]:
                    self.assertTrue(torch.equal(dt.predict(net, ds, k)[0], dt.predict(other, ds, k)[0]))

    def test_cli_flow_and_determinism(self):
        rows = [dict(example_id=str(i), answer=i % 2) for i in range(4)]
        ds = dataset()
        def fake_provenance(device, spec):
            env = {key: "cpu" for key in ("device", "python", "torch", "transformers", "numpy",
                                          "torch_cuda", "torch_hip")}
            return dict(precision={"deterministic": torch.are_deterministic_algorithms_enabled()},
                        environment=env, source_sha256={}, model_sha256={}, data_manifest={})
        self.enterContext(mock.patch.object(dt, "provenance", side_effect=fake_provenance))
        self.enterContext(mock.patch.object(dt, "index_rows", return_value=rows))
        self.enterContext(mock.patch.object(dt, "load_tokenizer_and_model", side_effect=lambda *a: (None, model())))
        self.enterContext(mock.patch.object(tr, "load_chinese_splits", return_value=(rows, rows, [])))
        self.enterContext(mock.patch.object(dt, "make_batches", return_value=ds))
        self.enterContext(mock.patch.dict(dt.os.environ))
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.enterContext(mock.patch.object(tr, "ATT_DIR", Path(tmp)))
            args = argparse.Namespace(run_id="unit", seed=42, arm="R1BL", smoke=False, eval=False,
                                      micro_scale=1., cpu=True, deterministic=True)
            with mock.patch.object(dt, "EXPECTED_UPDATES", 6):
                meta = dt.run(args)
            self.assertEqual(meta["updates"], 6)
            args.eval = True
            args.deterministic = False
            with self.assertRaises(ValueError):
                dt.run(args)
            args.deterministic = True
            ev = dt.run(args)
            self.assertEqual(ev["budgets"], [1, 2, 3, 4])
            self.assertEqual(ev["checkpoint_sha256"], meta["checkpoint_sha256"])
            with self.assertRaises(FileExistsError):
                dt.run(args)
            path = Path(tmp) / "unit/R1BL/s42"
            self.assertEqual(json.loads((path / "config.json").read_text())["deterministic"], True)
            self.assertTrue((path / "dev.npz").exists())
            args.run_id, args.smoke, args.eval = "smoke", True, False
            with mock.patch.object(dt, "EXPECTED_UPDATES", 6):
                smoke = dt.run(args)
            self.assertEqual(smoke["reload_max_diff"], 0)
            args.eval, args.smoke = True, False
            with self.assertRaises(ValueError):
                dt.run(args)


if __name__ == "__main__":
    unittest.main()
