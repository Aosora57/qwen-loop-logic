"""Synthetic end-to-end checks in temporary directories, no device or model load."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import specialize_report as report
from test_decision_report import fixture


def dump(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def prepare(root):
    for arm in ("B0", "E0"):
        fixture(root, arm, 42, "cuda:0")
        source = root / "unit" / arm / "s42"
        t, e = [report.read(source / f) for f in ("train.json", "eval_dev.json")]
        t["layer_tokens"] = 3 * (2800 if arm == "B0" else 4000)
        for row in t["history"]:
            row["layer_tokens"] = t["layer_tokens"] // 3
        e["environment"]["visible_devices_env"] = report.GPU2
        dump(source / "train.json", t)
        dump(source / "eval_dev.json", e)
    for arm, slots in (("S1A", 4), ("S1S", 1)):
        dst = root / "probe" / arm / "s42"
        dst.mkdir(parents=True)
        c, t, e = [report.read(source / f) for f in ("config.json", "train.json", "eval_dev.json")]
        for obj in (c, t, e):
            obj.update(arm=arm, run_id="probe", new_params=819200, params=c["base_params"]+819200)
        for obj in (c, e):
            obj["precision"]["adapter"] = "float32"
            for name in ("specialize.py", "specialize_train.py"):
                p = report.HERE / name
                obj["source_sha256"][str(p.relative_to(report.verify.REPO))] = report.digest(p)
        c["arm_spec"].update(rank=16//slots, slots=slots, adapter_scale=1.)
        c.update(**c["arm_spec"], new_param_names=["adapter_q_A", "adapter_q_B", "adapter_v_A", "adapter_v_B"], trainable_tensors=314,
                 inactive_policy="stacked_zero_grad_adamw")
        c["hyperparameters"]["adapter_lr"] = 1e-4
        dump(dst / "config.json", c)
        for f in ("best.pt", "dev.npz"):
            (dst / f).write_bytes((source / f).read_bytes())
        for row in t["history"]:
            row.update(round_exposures=[sum(row["budget_hist"][i:]) for i in range(1, 5)],
                       slot_correction_norm=[.1*row["epoch"]]*slots,
                       slot_projection_norm={"q": [.06*row["epoch"]]*slots, "v": [.08*row["epoch"]]*slots})
        values = {name: [.2]*slots for name in c["new_param_names"]}
        delta = dict.fromkeys(values, .2)
        t.update(round_exposures=np.sum([r["round_exposures"] for r in t["history"]], 0).tolist(),
                 config_sha256=report.digest(dst/"config.json"), adapter_macs_per_token_round=819200//slots,
                 slot_delta_max=values, slot_grad_max=values, slot_correction_norm=row["slot_correction_norm"],
                 new_param_grads=delta, new_param_delta=delta, slot_projection_norm=row["slot_projection_norm"])
        dump(dst / "train.json", t)
        with np.load(dst/"dev.npz") as f:
            variants = dict(repeat=f["logits"][:, 2], off=np.eye(4, dtype=np.float32)[f["gold"]])
            if arm == "S1A":
                for v in ("first", "last", "swap23", "reverse", "drop1", "drop2", "drop3", "mean"):
                    variants[v] = -variants["off"]
            np.savez(dst/"interventions.npz", ids=f["ids"], gold=f["gold"], **variants)
        e.update(slot_projection_norm=t["history"][0]["slot_projection_norm"],
                 slot_correction_norm=t["history"][0]["slot_correction_norm"],
                 config_sha256=t["config_sha256"], train_sha256=report.digest(dst/"train.json"),
                 dev_sha256=report.digest(dst/"dev.npz"), interventions=list(variants), repeat_exact=True,
                 interventions_sha256=report.digest(dst/"interventions.npz"))
        dump(dst/"eval_dev.json", e)


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.folder = self.root / "probe/S1A/s42"
        prepare(self.root)

    def build(self):
        with patch.object(report.verify, "validate_inputs"):
            return report.build("probe", "unit", [42], self.out, self.root)

    def test_report(self):
        s = self.build()
        self.assertEqual(s["paired"][s["primary"]]["ci95"], [0, 0])
        self.assertEqual(s["resources"]["S1A"][0]["train_adapter_forward_macs"], 660*204800)
        self.assertEqual(s["resources"]["S1S"][0]["chosen_norm"], [.1])
        off = s["paired"]["S1A@K3/off - S1A@K3"]
        self.assertGreater(off["fixed"][0], 0)
        self.assertEqual(off["spoiled"], [0])
        self.assertEqual(s["paired"]["S1A@K3/repeat - S1A@K3"]["changed"], 0)
        self.assertIn("S1A@K3/reverse", (self.out/"report.md").read_text())
        self.assertEqual(len((self.out/"predictions.csv").read_text().splitlines()), 25*1562+1)
        self.assertEqual(report.read(self.out/"summary.json"), s)
        with self.assertRaises(FileExistsError):
            self.build()

    def test_corrupt(self):
        meta = self.folder / "eval_dev.json"
        e = report.read(meta)
        e["environment"]["visible_devices_env"] = "other"
        dump(meta, e)
        with self.assertRaisesRegex(ValueError, "visible_devices_env"):
            self.build()
        e["environment"]["visible_devices_env"] = report.GPU2
        npz = self.folder/"interventions.npz"
        with np.load(npz) as f:
            data = dict(f)
        data["repeat"][0, 0] += .01
        np.savez(npz, **data)
        dump(meta, e)
        with self.assertRaisesRegex(ValueError, "interventions_sha256"):
            self.build()
        e["interventions_sha256"] = report.digest(npz)
        dump(meta, e)
        with self.assertRaisesRegex(ValueError, "K3 repeat"):
            self.build()
        self.assertFalse(self.out.exists())

    def test_selected_weights(self):
        path = self.folder/"eval_dev.json"
        obj = report.read(path)
        obj["slot_projection_norm"]["q"][1] *= 2
        dump(path, obj)
        with self.assertRaisesRegex(ValueError, "slot_projection_norm"):
            self.build()

    def test_exposure(self):
        t = report.read(self.folder/"train.json")
        loop = dict(layer_tokens_each=[4000]*3, budget_hist=[r["budget_hist"] for r in t["history"]])
        t["round_exposures"][2] += 1
        with self.assertRaisesRegex(ValueError, "round_exposures"):
            report.adapter_stats("S1A", t, {}, loop)


if __name__ == "__main__":
    unittest.main()
