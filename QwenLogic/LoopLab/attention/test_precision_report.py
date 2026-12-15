"""CPU-only synthetic report regressions. No live runs or model files are opened."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_pilot import manifest, report


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def fixture(root, arm, seed, path):
    folder = root / "trial" / arm / f"s{seed}"
    folder.mkdir(parents=True)
    single, gate, condition = arm == "B0", arm in ("E6", "E7"), arm in ("E5", "E7")
    mode = "hybrid" if condition else "causal"
    names = (["gate_logits"] if gate else []) + ([
        "step_embed.weight", "budget_embed.weight", "remaining_embed.weight"] if condition else [])
    budgets, k = report.ARM_BUDGETS[arm], 1 if single else 3
    rows = report.index_rows("dev")
    n, index = len(rows), report._file_sha256(report.INDEX)
    gold = np.array([r["answer"] for r in rows])
    logits = np.zeros((n, len(budgets), 4), np.float32)
    np.savez(folder / "dev.npz", ids=[r["example_id"] for r in rows], gold=gold, logits=logits)
    (folder / "best.pt").write_bytes(b"checkpoint")
    dev = report.metrics_for_logits(logits[:, 0], gold)
    del dev["hits"], dev["pred"]
    history = []
    rng = random.Random(2026 + seed)
    for epoch in (1, 2, 3):
        ks = [1 if single else rng.randint(1, 4) for _ in range(267)]
        history.append(dict(epoch=epoch, budget_hist=np.bincount(ks, minlength=5).tolist(),
                            dev=dev, layer_tokens=100, seconds=1, selected=epoch == 1))
    added = 640 * gate + 12288 * condition
    common = dict(run_id="trial", seed=seed, arm=arm, gate_path=path, params=596049920 + added,
                  new_params=added)
    precision = dict(gate_path=path, base="bfloat16", master="float32", autocast="bfloat16",
                     matmul_tf32=False, local_tf32=None if path == "P0" else False,
                     multiply="bfloat16" if path == "P0" else "float32",
                     projection="float32" if path == "P2" else "bfloat16", delta_projection=None)
    env = dict(platform="linux", python="3", torch="2", transformers="5", numpy="2", torch_hip=None,
               torch_cuda="12", device="cuda", cuda_available=True, model_dir="model",
               gpu=dict(count=1, name="A", total_memory_gib=32), visible_devices_env=f"GPU-{arm}")
    sources = ("attention_train.py", "attention_model.py", "attention_masks.py", "inner.py",
               "common.py", "../RecurStudy/core.py", "../extract.py", "../corpus.py")
    src = {str((report.HERE / f).resolve().relative_to(report.ROOT)): report._file_sha256(report.HERE / f)
           for f in sources}
    files = json.loads((report.HERE.parent / "repo.json").read_text("utf8"))["Data"]["Files"]
    info = dict(precision=precision, environment=env, source_sha256=src, budgets=budgets,
                model_sha256={r["Path"]: r["Sha256"] for r in files})
    sampling = "uniform 1..4 for partition, execute K=1" if single else "uniform 1..4 per batch"
    hp = dict(epochs=3, lr=1e-5, weight_decay=0.02, warmup_frac=0.06, grad_clip=1.0, micro_scale=1,
              optimizer="AdamW", schedule="cosine", dtype="bfloat16", loss="CE+0.5*Brier",
              microbatch_token_budget=[0, 7600, 5400, 4200, 3500], budget_sampling=sampling)
    save(folder / "config.json", dict(**common, **info, short=False, smoke=False, selection_budget=k,
         base_params=596049920, use_gate=gate, use_condition=condition, single=single, mode=mode,
         arm_spec=dict(mode=mode, condition=condition, gate=gate, single=single), new_param_names=names,
         hyperparameters=hp, data=dict(train=12126, dev=n, test=1594, train_tokens=2492412, manifest=manifest(index))))
    common.update(device="cuda", checkpoint_sha256=report._file_sha256(folder / "best.pt"),
                  config_sha256=report._file_sha256(folder / "config.json"))
    save(folder / "train.json", dict(**common, short=False, smoke=False, updates=801, chosen=1,
         history=history, micro_scale=1, train_tokens=2492412, selection_k=k, base_params=596049920,
         new_param_delta={name: 0.001 for name in names}))
    save(folder / "eval_dev.json", dict(**common, **info, n=n, split="dev", eval_index_sha256=index,
         validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=budgets)))
    if arm == "E6":
        hashes = {f: report._file_sha256(folder / f)
                  for f in ("best.pt", "config.json", "train.json", "eval_dev.json", "dev.npz")}
        hashes["eval_index.csv"] = index
        variants = ["original", "repeat", "gate_one", "gate_mean", "gate_reverse"]
        save(folder / "interventions.json", dict(**common, n=n, k=3, split="dev", precision=precision,
             sha256=hashes, repeat_max_abs_logit_error=0, results={
                 v: dict(dev, fixed=0, spoiled=0, changed=0, max_abs_logit_change=0) for v in variants}))


class TestPrecisionReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "reports" / "first"
        for arm in ("B0", "E0", "E5", "E6", "E7"):
            fixture(self.root, arm, 42, "P0" if arm == "B0" else "P2")

    def test_full_then_subset(self):
        summary = report.build_report("trial", base_dir=self.root, output_dir=self.out)
        self.assertIn("E7@K3 - E5@K3", summary["paired"])
        self.assertIn("门值置 1", (self.out / "report.md").read_text("utf8"))
        with self.assertRaises(FileExistsError):
            report.build_report("trial", base_dir=self.root, output_dir=self.out)
        subset = ["B0", "E0", "E6"]
        for seed in (43, 44):
            for arm in subset:
                fixture(self.root, arm, seed, "P0" if arm == "B0" else "P2")
        result = report.build_report("trial", seeds=[42, 43, 44], arms=subset, base_dir=self.root,
                                     output_dir=self.out.parent / "subset")
        self.assertEqual(result["paired"]["E6@K3 - E0@K3"]["fixed"], [0] * 3)
        self.assertFalse((self.root / "trial/summary.json").exists())

    def test_rejects_changes(self):
        for file, keys, bad in [
            ("config", ["short"], True), ("config", ["gate_path"], "P3"),
            ("config", ["environment", "torch"], "bad"), ("train", ["updates"], 800),
            ("train", ["chosen"], 3), ("train", ["checkpoint_sha256"], "bad"),
            ("train", ["history", 0, "budget_hist"], []), ("train", ["history", 0, "dev", "brier"], 0),
            ("eval_dev", ["precision", "projection"], "bfloat16"),
            ("eval_dev", ["source_sha256"], {}), ("eval_dev", ["model_sha256"], {}),
            ("eval_dev", ["eval_index_sha256"], "bad"), ("interventions", ["sha256", "dev.npz"], "bad"),
        ]:
            with self.subTest(file=file, keys=keys):
                path = self.root / "trial/E6/s42" / f"{file}.json"
                before = path.read_bytes()
                obj = cursor = json.loads(before)
                for key in keys[:-1]:
                    cursor = cursor[key]
                cursor[keys[-1]] = bad
                try:
                    save(path, obj)
                    with self.assertRaises(ValueError):
                        report.build_report("trial", base_dir=self.root, output_dir=self.out)
                    self.assertFalse(self.out.exists())
                finally:
                    path.write_bytes(before)
