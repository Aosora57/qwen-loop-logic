"""CPU-only tests of the gate precision training and evaluation protocols."""
import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import attention_eval as evaluation
import attention_train as train
from test_attention import sample_batch, tiny_lm


def batches(rows, tok, device):
    if len(rows) == 64:
        x, ends = sample_batch(batch=len(rows))
        items = [(x, ends, torch.arange(len(rows)))]
    else:
        x, ends = sample_batch(batch=1)
        items = [(x, ends, torch.tensor([i])) for i in range(len(rows))]
    return items, torch.zeros(len(rows), dtype=torch.long), len(rows) * x.shape[1]


class GateTraining(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cpu = torch.device("cpu")
        self.rows = [dict(example_id=str(i), answer=0) for i in range(267)]
        self.dev = self.rows[:2]
        self.enterContext(mock.patch.object(train, "ATT_DIR", self.root))
        self.enterContext(mock.patch.object(train, "model_hashes", return_value={"model.safetensors": "test"}))
        self.enterContext(mock.patch.object(train, "data_manifest", return_value={"files": [{"ok": True}]}))
        for module in (train, evaluation):
            self.enterContext(mock.patch.object(module, "load_chinese_splits",
                                                return_value=(self.rows, self.dev, [])))
            self.enterContext(mock.patch.object(module, "make_batches", side_effect=batches))
            self.enterContext(mock.patch.object(module, "load_tokenizer_and_model",
                                                side_effect=lambda *args: (None, tiny_lm())))
        self.enterContext(mock.patch.object(evaluation, "index_rows", return_value=self.dev))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_short(self):
        meta = train.train_arm("E7", 42, "short", cpu=True, short=True, gate_path="P3")
        path = self.root / "short/E7/s42"
        cfg = json.loads((path / "config.json").read_text())
        self.assertTrue(cfg["short"] and cfg["smoke"])
        self.assertEqual(cfg["schedule_steps"], 801)
        self.assertEqual(cfg["precision"]["delta_projection"], "float32")
        self.assertEqual(meta["updates"], 32)
        order = list(range(267))
        random.Random(42).shuffle(order)
        budgets = random.Random(2068)
        for i, row in enumerate(meta["history"]):
            self.assertEqual(row["batch"], order[i])
            self.assertEqual(row["k"], budgets.randint(1, 4))
            self.assertAlmostEqual(row["lr"], 1e-5 * (i + 1) / 48)
            self.assertGreater(row["grad_norm"], 0)
        self.assertTrue(meta["state_dict_keys_match"])
        self.assertEqual(meta["reload_max_diff"], 0)
        self.assertGreater(meta["new_param_delta"]["gate_logits"], 0)
        probes = meta["gate_probes"]
        self.assertEqual([p["update"] for p in probes], [0, 1, 8, 16, 32])
        self.assertTrue(all(p["n"] == 64 and p["k"] == 3 for p in probes))
        self.assertEqual(probes[0]["max_abs_diff"], 0)
        self.assertTrue(probes[-1]["above_noise"])
        self.assertFalse((path / "dev.npz").exists())
        with self.assertRaises(ValueError):
            evaluation.evaluate("E7", 42, "short", cpu=True)
        with self.assertRaises(FileExistsError):
            train.train_arm("E7", 42, "short", short=True, cpu=True)

    def test_smoke_and_paths(self):
        for arm, path in (("E6", "P0"), ("E5", "P3BF")):
            meta = train.train_arm(arm, 42, "smoke", cpu=True, smoke=True, gate_path=path)
            self.assertEqual([r["k"] for r in meta["history"]], [1, 4])
            self.assertEqual(meta["reload_max_diff"], 0)
            self.assertEqual(meta["gate_path"], path)
            self.assertEqual("gate_logits" in meta["new_param_delta"], arm == "E6")
        with self.assertRaises(ValueError):
            train.train_arm("B0", 42, "bad", cpu=True, gate_path="P3")
        with self.assertRaises(ValueError):
            train.train_arm("E6", 42, "bad", cpu=True, smoke=True, short=True)
        self.assertEqual(evaluation._evaluation_path({"arm": "E6"}, self.root), "P0")
        self.assertEqual(train.precision_info(self.cpu, "P3BF")["delta_projection"], "bfloat16")

    def test_train_eval_and_fingerprints(self):
        self.rows[:] = self.rows[:2]
        train.train_arm("E6", 42, "formal", cpu=True, gate_path="P2")
        result = evaluation.evaluate("E6", 42, "formal", cpu=True)
        self.assertEqual(result["gate_path"], "P2")
        path = self.root / "formal/E6/s42"
        cfg = json.loads((path / "config.json").read_text())
        current = train.provenance(self.cpu, train.MODEL_DIR, "P2")
        for key in ("model_sha256", "source_sha256", "precision", "data_manifest"):
            with self.assertRaises(ValueError):
                evaluation._check_provenance(cfg, dict(current, **{key: {}}))
        current["environment"]["torch"] = "other"
        with self.assertRaises(ValueError):
            evaluation._check_provenance(cfg, current)
        (path / "best.pt").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            evaluation.evaluate("E6", 42, "formal", cpu=True)

    def test_bad_gradient_does_not_update(self):
        net = train.AttentionDamped(tiny_lm(), "E6", gate_path="P3")
        params = list(net.parameters())
        master = [torch.nn.Parameter(v.detach().clone()) for v in params]
        opt = torch.optim.AdamW(master)
        schedule = train._scheduler(opt, 801)
        bs, y, _ = batches(self.dev, None, self.cpu)
        net.gate_logits.register_hook(lambda g: torch.full_like(g, float("nan")))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            train._micro_update(net, bs, y, 0, 1, 1, 1, self.cpu, params, master, opt, schedule)
        self.assertEqual(len(opt.state), 0)
        self.assertEqual(schedule.last_epoch, 0)

    def test_probe_failure_restores_training(self):
        net = train.AttentionDamped(tiny_lm(), "E6", gate_path="P1").train()
        with torch.no_grad():
            net.gate_logits.fill_(0.01)
        before = net.gate_logits.detach().clone()
        output = torch.zeros((2, 1, 4))
        with mock.patch.object(train, "predict_budgets", side_effect=[output, output, RuntimeError("failure")]):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                train._gate_probe(net, None, self.cpu, 1)
        self.assertTrue(net.training)
        self.assertTrue(torch.equal(before, net.gate_logits))


if __name__ == "__main__":
    unittest.main()
