"""Synthetic transfer runs in temporary directories. No GPU or checkpoint reads."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transfer_report as tr
from test_decision_report import fixture


def aux(arm):
    obj = dict(n=12126, base_loss=1.)
    if arm.startswith("S3"):
        obj.update(active_fraction=int(arm == "S3C"), cosine_distance=.2,
                   weighted_aux_loss=.02 if arm == "S3C" else 0.)
    else:
        a = 1 if arm == "S4U" else .2 if arm in ("S4A", "S4C") else 0
        b = .1 if arm in ("S4B", "S4C") else 0
        obj.update(eligible_a=.2, eligible_b=.1, active_1_to_3=a, active_3_to_1=b, kl_1_to_3=1.,
                   kl_3_to_1=1., masked_kl_1_to_3=a, masked_kl_3_to_1=b, weighted_aux_loss=.1*(a+b))
    return dict(aux=obj, loss=1+obj["weighted_aux_loss"])


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def prepare(root, arm):
    orig = root/"unit/E0/s42"
    folder = root/"unit"/arm/"s42"
    folder.mkdir(parents=True)
    c, t, e = [tr.read(orig/name) for name in ("config.json", "train.json", "eval_dev.json")]
    for obj in (c, t, e):
        obj["arm"] = arm
    f = tr.HERE/"transfer_train.py"
    for obj in (c, e):
        obj["source_sha256"][str(f.relative_to(tr.REPO))] = tr.digest(f)
    spec = tr.strategy(arm)
    c.update(**spec, arm_spec=spec, hyperparameters=tr.recipe(arm, 1.))
    dump(folder/"config.json", c)
    for name in ("best.pt", "dev.npz"):
        (folder/name).write_bytes((orig/name).read_bytes())
    i, j = spec["joint_budgets"]
    if arm.endswith("C"):
        with np.load(orig/"dev.npz") as f:
            z, y, ids = f["logits"], f["gold"], f["ids"]
        z[:, i-1] = np.eye(4, dtype=np.float32)[y]
        np.savez(folder/"dev.npz", ids=ids, logits=z, gold=y)
    cost = 239944800 if i == 2 else 189956300
    for row in t["history"]:
        row.update(**aux(arm), layer_tokens=cost, budget_hist=[267 if k in (i, j) else 0 for k in range(5)])
    t.update(selection_k=j, layer_tokens=3*cost, config_sha256=tr.digest(folder/"config.json"))
    dump(folder/"train.json", t)
    e["environment"]["visible_devices_env"] = tr.GPU2
    e.update(config_sha256=t["config_sha256"], dev_sha256=tr.digest(folder/"dev.npz"),
             train_sha256=tr.digest(folder/"train.json"))
    dump(folder/"eval_dev.json", e)


class TransferTests(unittest.TestCase):
    def test_loss_masks(self):
        for arm in tr.ARMS:
            row = aux(arm)
            tr.validate_aux(arm, row)
            row["loss"] += .1
            with self.assertRaisesRegex(ValueError, "Loss"):
                tr.validate_aux(arm, row)
        row = aux("S4A")
        row["aux"]["active_3_to_1"] = .1
        with self.assertRaisesRegex(ValueError, "direction"):
            tr.validate_aux("S4A", row)

    def test_family(self):
        for arms in (["S3J", "S4C"], ["S4A", "S4B"]):
            with self.assertRaisesRegex(ValueError, "same family"):
                tr.build("unit", arms, [42], Path("/unused_report_path"))

    @patch.object(tr.verify, "validate_inputs")
    def test_end_to_end(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, "E0", 42)
            for family in ("S3", "S4"):
                arms = [family+"J", family+"C"]
                for a in arms:
                    prepare(root, a)
                out = root/family
                s = tr.build("unit", arms, [42], out, root)
                self.assertEqual(tr.read(out/"summary.json"), s)
                self.assertLess(s["net_gain_delta"][arms[1]]["ci95"][1], 0)
                self.assertEqual(len((out/"predictions.csv").read_text().splitlines()), 1562*8+1)
                self.assertIn("复制率", (out/"report.md").read_text())
                with self.assertRaises(FileExistsError):
                    tr.build("unit", arms, [42], out, root)
                path = root/"unit"/arms[0]/"s42"/"train.json"
                path.write_bytes(path.read_bytes()+b" ")
                with self.assertRaisesRegex(ValueError, "train_sha256"):
                    tr.build("unit", arms, [42], root/"bad", root)
                self.assertFalse((root/"bad").exists())


if __name__ == "__main__":
    unittest.main()
