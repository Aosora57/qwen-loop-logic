"""Temporary synthetic S6 data and an in-memory frozen reference."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import momentum_report as mr
from test_decision_report import fixture


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def prepare(root, seed):
    fixture(root, "E0", seed, "cuda:0")
    orig = root/"unit/E0"/f"s{seed}"
    with np.load(orig/"dev.npz") as f:
        z, ids, y = f["logits"][:, :2], f["ids"], f["gold"]
    c = mr.read(orig/"config.json")
    hp = dict(c["hyperparameters"], budget_sampling="uniform 1..4 for partition, execute K=1")
    source = dict(seed=seed, chosen=1, train_seconds=3, train_peak_gib=1, layer_tokens=2499425*28*3,
                  source_sha256=c["source_sha256"], hyperparameters=hp, sha256={"best.pt": "base"+str(seed)})
    timing = dict(seconds=1.562, ms_per_sample=1., peak_gib=1., batch_count=36)
    keys = ("B0", "FE", "FH", "FM")
    ref = dict(source=source, latency=dict.fromkeys(keys, timing),
               sha256={"summary.json": "summary"+str(seed), "scores.npz": "scores"+str(seed)})
    scores = dict.fromkeys(keys, mr.ranks.rank_scores(z[:, 0], y))
    shared = dict(protocol=dict(environment=mr.dr.report._environment(c["environment"]), precision=c["precision"]),
                  validation=dict(model=c["model_sha256"], manifest=c["data"]["manifest"]))
    for arm, name in mr.WINDOW.items():
        dst = root/"unit"/arm/f"s{seed}"
        dst.mkdir(parents=True)
        c, t, e = [mr.read(orig/f) for f in ("config.json", "train.json", "eval_dev.json")]
        for obj in (c, t, e):
            obj["arm"] = arm
        for obj in (c, e):
            obj["budgets"] = [1, 2]
            for file in ("momentum_train.py", "frozen_sweep.py"):
                path = mr.HERE/file
                obj["source_sha256"][str(path.relative_to(mr.REPO))] = mr.digest(path)
        spec = dict(c["arm_spec"], budgets=[1, 2], selection_budget=2, joint_budgets=[2], window=mr.frozen.PLAN[name])
        c.update(**spec, arm_spec=spec, frozen_replay=dict(name=name, exact_k1=True, exact_k2=True,
                 scores_sha256="scores42", summary_sha256="summary42", checkpoint_sha256="base42"))
        c["hyperparameters"]["budget_sampling"] = "fixed K2"
        save(dst/"config.json", c)
        (dst/"best.pt").write_bytes((orig/"best.pt").read_bytes())
        for h in t["history"]:
            h.update(budget_hist=[0, 0, 267, 0, 0], layer_tokens=2499425*32)
        t.update(config_sha256=mr.digest(dst/"config.json"), selection_k=2, layer_tokens=2499425*32*3)
        save(dst/"train.json", t)
        np.savez(dst/"dev.npz", ids=ids, gold=y, logits=z)
        np.savez(dst/"cross.npz", ids=ids, gold=y, logits=np.eye(4, dtype=np.float32)[y])
        e["environment"]["visible_devices_env"] = mr.GPU2
        e["validation"]["budget_order"] = [1, 2]
        e.update(latency={"1": timing, "2": timing}, config_sha256=t["config_sha256"],
                 cross_method=mr.CROSS[arm], cross_latency=timing, cross_sha256=mr.digest(dst/"cross.npz"),
                 train_sha256=mr.digest(dst/"train.json"), dev_sha256=mr.digest(dst/"dev.npz"))
        save(dst/"eval_dev.json", e)
    return scores, ref, shared


class MomentumTest(unittest.TestCase):
    def test_end_to_end(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            values, ref, shared = prepare(root, 43)
            def refs(run, source, seed, ids, gold, groups, state):
                state.update(shared)
                if seed == 42:
                    return {}, dict(source=dict(sha256={"best.pt": "base42"}),
                                    sha256={"summary.json": "summary42", "scores.npz": "scores42"})
                return values, ref
            out = root/"report"
            with patch.object(mr, "references", refs), patch.object(mr, "ROOT", root):
                s = mr.build("unit", "src", "frozen", [43], out)
                self.assertEqual(mr.read(out/"summary.json"), s)
                self.assertEqual(len((out/"predictions.csv").read_text().splitlines()), 1562*13+1)
                self.assertIn("探索性", (out/"report.md").read_text())
                delta = s["paired"]["S6H@cross - S6H@K2"]
                self.assertGreater(delta["fixed"][0], 0)
                self.assertEqual(delta["wrong_switch"], [0])
                with self.assertRaises(FileExistsError):
                    mr.build("unit", "src", "frozen", [43], out)
                p = root/"unit/S6E/s43/eval_dev.json"
                ev = mr.read(p)
                ev["cross_method"] = "euler"
                save(p, ev)
                with self.assertRaisesRegex(ValueError, "cross_method"):
                    mr.build("unit", "src", "frozen", [43], root/"fail")
                self.assertFalse((root/"fail").exists())

    def test_cross_alignment_and_finite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [dict(example_id="one", answer=0)]
            np.savez(path/"dev.npz", ids=["one"], gold=[0], logits=np.zeros((1, 2, 4), np.float32))
            for name, z in (("two", 0.), ("one", np.nan)):
                np.savez(path/"cross.npz", ids=[name], gold=[0], logits=np.full((1, 4), z, np.float32))
                with self.assertRaises(ValueError):
                    mr.predictions(path, rows)


if __name__ == "__main__":
    unittest.main()
