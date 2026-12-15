"""在临时目录模拟五组独立评测，无需模型或本地训练产物。"""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from . import verify_pilot as audit
else:
    import verify_pilot as audit

report = audit.report


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


class PilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name) / "trial"
        rows = report.index_rows("dev")
        ids = [r["example_id"] for r in rows]
        gold = np.array([r["answer"] for r in rows])
        digest = report._file_sha256(report.INDEX)
        data = dict(train=12126, test=1594, dev=len(rows), train_tokens=2492412,
                    manifest=audit.manifest(digest))
        rng = np.random.default_rng(43)
        for arm, mode in audit.MODES.items():
            path = cls.root / arm / "s43"
            path.mkdir(parents=True)
            budgets = report.ARM_BUDGETS[arm]
            single = len(budgets) == 1
            k = 1 if single else 3
            common = dict(run_id="trial", arm=arm, seed=43, params=audit.PARAMS, new_params=0)
            # 仅模拟 CUDA 元数据，测试全程在 CPU 上运行。
            card = 2 if arm in ("B0", "E0") else 3
            env = dict(command=arm, python="3", torch="2", transformers="5", numpy="2",
                       model_dir="model", device="cuda", git={"sha": "a"},
                       gpu=dict(name="RTX 5090", count=1, total_memory_gib=31.36),
                       visible_devices_env=f"GPU-00000000-0000-0000-0000-{card:012d}")
            sampling = "uniform 1..4 for partition, execute K=1" if single else "uniform 1..4 per batch"
            hp = dict(epochs=3, lr=1e-5, weight_decay=0.02, warmup_frac=0.06, grad_clip=1.0,
                      optimizer="AdamW", schedule="cosine", dtype="bfloat16", micro_scale=1,
                      loss="CE+0.5*Brier", microbatch_token_budget=[0, 7600, 5400, 4200, 3500],
                      budget_sampling=sampling, optimizer_fused=False)
            spec = dict(mode=mode, condition=False, gate=False, single=single)
            write(path / "config.json", dict(**common, smoke=False, arm_spec=spec, mode=mode,
                  single=single, use_condition=False, use_gate=False, new_param_names=[],
                  budgets=budgets, base_params=audit.PARAMS, data=data, selection_budget=k,
                  hyperparameters=hp, environment=env))
            logits = rng.standard_normal((len(rows), len(budgets), 4), dtype=np.float32)
            np.savez(path / "dev.npz", ids=ids, gold=gold, logits=logits)
            (path / "best.pt").write_bytes(b"stub")
            write(path / "eval_dev.json", dict(**common, split="dev", n=len(rows), budgets=budgets,
                  peak_gib=0, checkpoint_sha256=report._file_sha256(path / "best.pt"), eval_index_sha256=digest,
                  validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=budgets),
                  latency={str(b): dict(ms_per_sample=1) for b in budgets}))
            m = report.metrics_for_logits(logits[:, k - 1], gold)
            dev = {key: m[key] for key in ("n", "pct", "correct", "nll", "brier")}
            dev["nll"] += 1e-6
            history = []
            schedule = random.Random(2026 + 43)
            for epoch in (1, 2, 3):
                ks = [1 if single else schedule.randint(1, 4) for _ in range(267)]
                history.append(dict(epoch=epoch, selected=epoch <= 2, seconds=1, layer_tokens=10,
                                    budget_hist=np.bincount(ks, minlength=5).tolist(),
                                    dev=dict(dev, nll=dev["nll"] + (epoch == 1))))
            write(path / "train.json", dict(**common, base_params=audit.PARAMS, smoke=False,
                  updates=801, train_tokens=data["train_tokens"], selection_k=k, chosen=2,
                  micro_scale=1, device="cuda", new_param_delta={}, history=history,
                  total_seconds=3, peak_gib=0))
        report.build_report("trial", seeds=[43], base_dir=cls.root.parent)

    def verify(self):
        return audit.verify("trial", 43, self.root.parent)

    def test_complete_read_only(self):
        def snapshots():
            return {p: p.stat().st_mtime_ns for p in self.root.rglob("*")}
        before = snapshots()
        result = self.verify()
        self.assertEqual(before, snapshots())
        self.assertEqual(result["pp"], round((result["fixed"][0] - result["spoiled"][0]) * 100 / 1562, 4))

    def test_reject_changes(self):
        for name, keys, value in [
            ("config", ["data", "manifest", "files", 0, "ok"], False),
            ("config", ["environment", "torch"], "other"),
            ("config", ["environment", "device"], "cpu"),
            ("config", ["environment", "gpu", "name"], "other"),
            ("config", ["environment", "gpu", "total_memory_gib"], 24),
            ("config", ["environment", "gpu", "count"], 2),
            ("config", ["environment", "visible_devices_env"], "2,3"),
            ("config", ["hyperparameters", "optimizer_fused"], True),
            ("train", ["updates"], 800),
            ("train", ["history", 2, "budget_hist"], [0, 267, 0, 0, 0]),
            ("train", ["history", 1, "dev", "brier"], 0),
            ("train", ["chosen"], 3),
            ("eval_dev", ["checkpoint_sha256"], "bad"),
            ("summary", ["metrics", "E3", "3", "pct"], 0),
            ("summary", ["paired", "E3@K3 - E0@K3", "fixed"], [-1]),
            ("summary", ["comparisons", 0, "spoiled"], [-1]),
        ]:
            with self.subTest(file=name, keys=keys):
                path = (self.root if name == "summary" else self.root / "E3/s43") / f"{name}.json"
                original = path.read_bytes()
                obj = cursor = json.loads(original)
                for key in keys[:-1]:
                    cursor = cursor[key]
                cursor[keys[-1]] = value
                try:
                    write(path, obj)
                    with self.assertRaises(ValueError):
                        self.verify()
                finally:
                    path.write_bytes(original)

    def test_missing_predictions(self):
        path = self.root / "predictions.csv"
        original = path.read_bytes()
        try:
            path.write_bytes(original[:original.rfind(b"\n", 0, -1) + 1])
            with self.assertRaisesRegex(ValueError, "predictions.csv"):
                self.verify()
        finally:
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
