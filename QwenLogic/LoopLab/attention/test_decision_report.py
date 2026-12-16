"""CPU-only regression tests. All training outputs are synthetic and temporary."""
import csv
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_report as dr
from attention import decision_train as dt


class MockNet:
    def __init__(self, arm):
        self.spec = dr.ARMS[arm]
        self.head = None if self.spec["head"] == "letter" else self.spec["head"]
        self.single, self.hidden_size = self.spec["single"], 1024
        self.base = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: dr.BASE)])
        keys = [] if not self.head else ["head.query.weight", "head.key.weight"]
        if self.head in ("cosine", "residual"):
            keys.insert(0, "head.log_scale" if self.head == "cosine" else "head.alpha")
        self.keys = keys

    def named_parameters(self):
        return [(key, SimpleNamespace(numel=lambda key=key: 262144 if key.endswith("weight") else 1)) for key in self.keys]

    def parameters(self):
        return self.base.parameters() + [SimpleNamespace(numel=lambda: 0)] * 309 + [
            p for _, p in self.named_parameters()]


def fixture(root, arm, seed, device="cuda"):
    folder = root / "unit" / arm / f"s{seed}"
    folder.mkdir(parents=True)
    net = MockNet(arm)
    args = SimpleNamespace(run_id="unit", arm=arm, seed=seed, deterministic=True, smoke=False, micro_scale=1.)
    env = dict(platform="linux", python="3", torch="2", numpy="2", transformers="5", device="cuda",
               cuda_available=True, torch_cuda="12", torch_hip=None, model_dir="model",
               gpu=dict(name="test", total_memory_gib=32, count=1), visible_devices_env=f"GPU-{arm}")
    precision = dict(gate_path="P0", base="bfloat16", autocast="bfloat16", master="float32",
                     projection="bfloat16", multiply="bfloat16", delta_projection=None, local_tf32=None,
                     deterministic=True, readout="float32", matmul_tf32=False, cublas_workspace_config=":4096:8")
    files = dr.read(dr.report.HERE.parent / "repo.json")["Data"]["Files"]
    index = dr.sha(dr.report.INDEX)
    info = dict(source_sha256=dr.sources(None), environment=env, precision=precision,
                model_sha256={f["Path"]: f["Sha256"] for f in files}, data_manifest=dr.manifest(index))
    cfg = dt.configuration(args, net, info, 2492412)
    dr.write(folder / "config.json", cfg)
    (folder / "best.pt").write_bytes(b"synthetic")
    rows = dr.report.index_rows("dev")
    ids, y = [r["example_id"] for r in rows], np.array([r["answer"] for r in rows])
    z = np.zeros((len(y), len(cfg["budgets"]), 4), np.float32)
    z[:, :, 0 if arm == "B0" else 1] = 1.
    np.savez(folder / "dev.npz", ids=ids, gold=y, logits=z)
    dev = dr.report.metrics_for_logits(z[:, 0], y)
    del dev["pred"], dev["hits"]
    history = []
    rng = random.Random(2026 + seed)
    for ep in (1, 2, 3):
        hist = [0] * 5
        for _, budget in dr.tr._epoch_batches(267, random.Random(seed), rng):
            for k in cfg["joint_budgets"] or [1 if cfg["single"] else budget]:
                hist[k] += 1
        history.append(dict(epoch=ep, selected=ep == 1, dev=dev, layer_tokens=100, seconds=1, peak=2,
                            loss=1., budget_hist=hist))
    common = {key: cfg[key] for key in ("arm", "seed", "run_id", "deterministic", "head", "params", "new_params")}
    common.update(device=device, checkpoint_sha256=dr.sha(folder / "best.pt"),
                  config_sha256=dr.sha(folder / "config.json"))
    delta = dict.fromkeys(net.keys, 0.001)
    dr.write(folder / "train.json", dict(**common, base_params=dr.BASE, smoke=False, short=False, gate_path="P0",
             train_tokens=2492412, updates=801, micro_scale=1., selection_k=cfg["selection_budget"], chosen=1,
             peak_gib=2, total_seconds=3, layer_tokens=300, history=history, new_param_grads=delta, new_param_delta=delta))
    del info["data_manifest"]
    dr.write(folder / "eval_dev.json", dict(**common, **info, tree=None, split="dev", n=len(y),
             budgets=cfg["budgets"], eval_index_sha256=index, peak_gib=1.,
             validation=dict(ids_match=True, gold_match=True, budget_order=cfg["budgets"], finite=True),
             latency={str(k): dict(seconds=1.562, ms_per_sample=1., peak_gib=1., batch_count=36)
                      for k in cfg["budgets"]}))


class TestDecisionReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "screen"

    def test_paired_subset(self):
        arms = ["B0", "R1B"]
        seeds = [42, 43, 44]
        for a in arms:
            for seed in seeds:
                fixture(self.base, a, seed, device="cuda:0")
        s = dr.build("unit", arms, seeds, self.out, self.base)
        self.assertEqual(s["paired"]["R1B@K1 - B0@K1"]["changed_each"], [1562] * 3)
        with (self.out / "predictions.csv").open(encoding="utf-8-sig") as fp:
            self.assertEqual(len(list(csv.reader(fp))), 1562 * 6 + 1)
        with self.assertRaises(FileExistsError):
            dr.build("unit", arms, seeds, self.out, self.base)

    def test_joint_cost_and_controls(self):
        arms = ["B0", "E0", "R3A", "R3B", "R1A", "R1AL"]
        for arm in arms:
            fixture(self.base, arm, 42)
        s = dr.build("unit", arms, [42], self.out, self.base)
        self.assertIn("R1AL@K3 - R1A@K1", s["paired"])
        self.assertIn("R3B@K3 - E0@K3", s["paired"])
        self.assertEqual(s["paired"]["R3B@K3 - R3B@K1"]["pp"], 0)
        pairs = dr.comparisons(list(dr.ARMS))
        for pair in [("R2B", 1, "R2A", 1), ("R2D", 3, "R1AL", 3), ("R2DC", 3, "R2CC", 1)]:
            self.assertIn(pair, pairs)

    def test_reject_mismatch(self):
        fixture(self.base, "R3B", 42)
        for name, keys, bad in [
            ("train", ["device"], "cuda:1"), ("eval_dev", ["device"], "cuda:0"),
            ("config", ["smoke"], True), ("config", ["source_sha256"], {}),
            ("train", ["updates"], 32), ("train", ["history", 1, "budget_hist"], [0, 267, 0, 0, 0]),
            ("train", ["chosen"], 3), ("train", ["micro_scale"], .5),
            ("train", ["history", 0, "dev", "brier"], 0), ("eval_dev", ["split"], "test"),
            ("eval_dev", ["environment", "torch"], "bad"), ("eval_dev", ["checkpoint_sha256"], "bad"),
            ("eval_dev", ["budgets"], [1, 3, 2, 4]),
        ]:
            with self.subTest(file=name, keys=keys):
                path = self.base / "unit/R3B/s42" / f"{name}.json"
                original = path.read_bytes()
                obj = cursor = json.loads(original)
                for key in keys[:-1]:
                    cursor = cursor[key]
                cursor[keys[-1]] = bad
                try:
                    path.write_text(json.dumps(obj), encoding="utf8")
                    with self.assertRaises(ValueError):
                        dr.build("unit", ["R3B"], [42], self.out, self.base)
                    self.assertFalse(self.out.exists())
                finally:
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
