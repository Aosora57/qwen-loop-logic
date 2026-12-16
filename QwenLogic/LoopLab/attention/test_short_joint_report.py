"""Synthetic CPU tests for T1 exact K1 reuse, factorial pairing and output safety."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import short_joint_report as t
from test_transfer_report import prepare, fixture, dump


def create(root):
    fixture(root, "E0", 42)
    fixture(root, "B0", 42)
    b0 = root/"decision01/B0/s42"
    b0.parent.mkdir(parents=True)
    (root/"unit/B0/s42").rename(b0)
    c, train, e = [t.read(b0/name) for name in ("config.json", "train.json", "eval_dev.json")]
    c["run_id"] = train["run_id"] = e["run_id"] = "decision01"
    e["environment"]["visible_devices_env"] = t.GPU2
    dump(b0/"config.json", c)
    train["config_sha256"] = e["config_sha256"] = t.digest(b0/"config.json")
    dump(b0/"train.json", train)
    dump(b0/"eval_dev.json", e)
    for a, src in t.LONG.items():
        prepare(root, src)
        path = root/"unit"/src/"s42"
        out = root/"test"/a/"s42"
        out.mkdir(parents=True)
        c, train, e = [t.read(path/name) for name in ("config.json", "train.json", "eval_dev.json")]
        hashes = {f: t.digest(path/f) for f in ("config.json", "train.json", "eval_dev.json", "best.pt", "dev.npz")}
        with np.load(path/"dev.npz") as f:
            ids, y, z = f["ids"], f["gold"], f["logits"]
        np.savez(out/"single.npz", ids=ids, gold=y, logits=z[:, 0])
        info = {key: e[key] for key in ("model_sha256", "source_sha256", "precision", "environment")}
        info["data_manifest"] = c["data"]["manifest"]
        dump(out/"witness.json", dict(run_id="test", source_run="unit", arm=a, source_arm=src,
             seed=42, n=len(y), split="dev", exact_k1=True, k1_max_abs_diff=0., chosen=1,
             source_hashes=hashes, single_sha256=t.digest(out/"single.npz"), provenance=info,
             script_sha256=t.digest(t.HERE/"short_joint_witness.py")))
        short = "T1C" if a == "T1A" else "T1D"
        folder = root/"test"/short/"s42"
        folder.mkdir(parents=True)
        for obj in (c, train, e):
            obj.update(run_id="test", arm=short)
        for obj in (c, e):
            obj.update(budgets=[1, 2, 3])
            p = t.HERE/"short_joint.py"
            obj["source_sha256"][str(p.relative_to(t.REPO))] = t.digest(p)
        c["arm_spec"].update(window=t.WINDOW, budgets=c["budgets"])
        c.update(window=t.WINDOW)
        c["environment"]["visible_devices_env"] = t.GPU3
        e["environment"]["visible_devices_env"] = t.GPU4
        dump(folder/"config.json", c)
        (folder/"best.pt").write_bytes((path/"best.pt").read_bytes())
        train.update(layer_tokens=3*2499425*64, config_sha256=t.digest(folder/"config.json"))
        for h in train["history"]:
            h["layer_tokens"] = 2499425*64
        dump(folder/"train.json", train)
        np.savez(folder/"dev.npz", ids=ids, gold=y, logits=z[:, :3])
        del e["latency"]["4"]
        e["validation"]["budget_order"] = c["budgets"]
        e.update(exact_k1=True, k1_max_abs_diff=0., train_sha256=t.digest(folder/"train.json"),
                 config_sha256=train["config_sha256"], dev_sha256=t.digest(folder/"dev.npz"))
        dump(folder/"eval_dev.json", e)


class T1Tests(unittest.TestCase):
    def test_card_policy(self):
        c2, c3, c4, unknown = [dict(visible_devices_env=g) for g in (t.GPU2, t.GPU3, t.GPU4, "GPU-other")]
        self.assertEqual(t.short_cards("t101", "T1C", 43, c3, c4)["eval_card"], 4)
        self.assertEqual(t.short_cards("t101", "T1C", 44, c4, c3)["eval_card"], 3)
        self.assertEqual(t.short_cards("t101", "T1C", 44, c4, c4)["train_card"], 4)
        for arm in t.SHORT:
            self.assertEqual(t.short_cards("new", arm, 42, c4, c3)["eval_card"], 3)
            self.assertEqual(t.short_cards("new", arm, 43, c3, c4)["eval_card"], 4)
            with self.assertRaisesRegex(ValueError, "new T1C/D"):
                t.short_cards("new", arm, 44, c3, c2)
        for arm, seed, training, evaluation in (("T1C", 42, c2, c4), ("T1D", 43, c2, c3),
                ("T1C", 43, c4, c4), ("T1C", 44, c4, c2), ("T1C", 43, c3, unknown),
                ("T1C", 44, unknown, c4)):
            with self.assertRaises(ValueError):
                t.short_cards("t101", arm, seed, training, evaluation)

    @patch.object(t.tr.verify, "validate_inputs")
    def test_witness_and_historical_cards(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create(root)
            for arm, gpu in (("T1A", t.GPU3), ("T1B", t.GPU4)):
                p = root/"test"/arm/"s42"/"witness.json"
                meta = t.read(p)
                meta["provenance"]["environment"]["visible_devices_env"] = gpu
                dump(p, meta)
            _, resources, _, _ = t.load("test", "unit", [42], reuse_only=True, base=root)
            for arm, card in (("T1A", 3), ("T1B", 4)):
                self.assertEqual(resources[arm][0]["witness"]["witness_card"], card)
                self.assertEqual(resources[arm][0]["eval_card"], 2)
            meta["provenance"]["environment"]["visible_devices_env"] = "unknown"
            dump(p, meta)
            with self.assertRaisesRegex(ValueError, "UUID"):
                t.load("test", "unit", [42], reuse_only=True, base=root)
            p = root/"unit/S4J/s42/eval_dev.json"
            meta = t.read(p)
            meta["environment"]["visible_devices_env"] = t.GPU4
            dump(p, meta)
            with self.assertRaisesRegex(ValueError, "visible_devices_env"):
                t.load("test", "unit", [42], reuse_only=True, base=root)

    @patch.object(t.tr.verify, "validate_inputs")
    def test_pinned_historical_witness(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create(root)
            (root/"test").rename(root/"t101")
            for arm in t.LONG:
                path = root/"t101"/arm/"s42/witness.json"
                m = t.read(path)
                m.update(run_id="t101", script_sha256=t.T101_WITNESS_SHA256)
                dump(path, m)
            t.load("t101", "unit", [42], reuse_only=True, base=root)
            m["provenance"]["environment"]["visible_devices_env"] = t.GPU3
            dump(path, m)
            with self.assertRaisesRegex(ValueError, "requires card 2"):
                t.load("t101", "unit", [42], reuse_only=True, base=root)
            m["provenance"]["environment"]["visible_devices_env"] = t.GPU2
            m["script_sha256"] = t.digest(t.HERE/"short_joint_witness.py")
            dump(path, m)
            with self.assertRaisesRegex(ValueError, "script_sha256"):
                t.load("t101", "unit", [42], reuse_only=True, base=root)

    def test_interaction(self):
        def ranks(correct):
            return dict(rank=np.array([[1 if x else 2 for x in correct]]*3))
        scores = {a: {1: ranks([1, 0]), 3: ranks([0, 1])} for a in t.ARMS}
        scores["T1B"][3] = ranks([0, 0])
        scores["T1D"][3] = ranks([1, 1])
        m = t.factorial(scores, [1, 1])["(D-C)-(B-A)"]
        self.assertEqual(m["K3"]["net_each"], [2, 2, 2])
        self.assertEqual(m["K1"]["pp"], 0.)
        self.assertEqual(m["gain"]["ci95"], [100., 100.])

    def test_k2_events(self):
        # First two items switch toward K3, last two switch away. One item
        # in each pair repeats twice and the other repeats in every seed.
        base = np.array([[1, 1, 0, 0]] * 3, dtype=bool)
        k2 = ~base
        k2[2, [1, 3]] = base[2, [1, 3]]
        results = t.k2_events(base, base, k2, base)
        for label in ("001", "110", "K2→K3 改对", "K2→K3 改错"):
            self.assertEqual(results["events"][label], dict(each=[2, 2, 1], total=5, unique=2,
                                                           at_least_two=2, all_three=1))
        self.assertEqual(results["decomposition"]["counts"]["001"], 5)
        self.assertEqual(results["decomposition"]["counts"]["110"], 5)
        later = t.k2_events(base[1:], base[1:], k2[1:], base[1:])
        self.assertIsNone(later["events"]["110"]["all_three"])
        self.assertEqual(later["events"]["110"]["at_least_two"], 1)

    def test_k2_cohorts(self):
        def item(hits):
            z = np.zeros((2, 4), np.float32)
            z[:, 0], z[:, 1] = hits, .5
            return t.ranks.rank_scores(z, np.zeros(2, int))

        base = t.ranks.stack([item([1, 0])]*3)
        scores = {"B0": {1: base}, **{a: dict.fromkeys((1, 2, 3), base) for a in t.SHORT}}
        scores["T1D"][2] = t.ranks.stack([item([0, 0]), item([1, 1]), item([0, 1])])
        result = t.k2_diagnostics(scores, [1, 1], [44, 42, 43])
        self.assertEqual(list(result), ["42", "43", "44", "43/44", "42/43/44"])
        self.assertEqual(result["42"]["paired"]["D2-C2"]["ci95"], [50., 50.])
        late = result["43/44"]
        self.assertEqual(late["metrics"]["D2"]["correct_each"], [1, 0])
        self.assertEqual(len(late["paired"]), 7)
        events = late["k2_events"]["T1D"]["events"]
        self.assertEqual(events["K2→K3 改对"]["each"], [1, 1])
        self.assertEqual(events["K2→K3 改错"]["each"], [1, 0])
        self.assertEqual(events["001"]["each"], [1, 0])
        self.assertEqual(events["110"]["each"], [1, 1])
        for key in ("D2-C2", "D2-B0", "D2-D1", "D2-D3"):
            p = late["paired"][key]
            self.assertEqual((p["fixed"], p["spoiled"], p["net"]), (1, 2, -1))
            self.assertEqual(p["ci95"], [-25., -25.])
            self.assertGreater(p["delta_nll"], 0)
            self.assertGreater(p["delta_brier"], 0)

    @patch.object(t.tr.verify, "validate_inputs")
    def test_output(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create(root)
            out = root/"reports/dev"
            s = t.build("test", "unit", [42], out, base=root)
            self.assertEqual(s, t.read(out/"summary.json"))
            self.assertEqual(s["effects"][s["primary"].split()[0]]["K3"]["ci95"], [0., 0.])
            self.assertEqual(len((out/"predictions.csv").read_text().splitlines()), 4*1562+1)
            self.assertIn("净恢复", (out/"report.md").read_text())
            self.assertIn("评测卡", (out/"report.md").read_text())
            self.assertIn("跨卡记录分开列示", (out/"report.md").read_text())
            for a, values in s["resources"].items():
                self.assertEqual(values[0]["eval_card"], 4 if a in t.SHORT else 2)
            self.assertIn("| 4 | — | 1 |", (out/"report.md").read_text())
            self.assertIn("D2-C2", (out/"report.md").read_text())
            self.assertEqual(list(s["k2_diagnostics"]), ["42"])
            self.assertIn("按题号跨种子重合", (out/"report.md").read_text())
            self.assertIsNone(s["k2_diagnostics"]["42"]["k2_events"]["T1C"]["events"]["001"]["at_least_two"])
            with self.assertRaises(FileExistsError):
                t.build("test", "unit", [42], out, base=root)
            path = root/"test/T1A/s42"
            with np.load(path/"single.npz") as f:
                data = dict(f)
            data["logits"][0, 0] += .001
            np.savez(path/"single.npz", **data)
            meta = t.read(path/"witness.json")
            meta.update(single_sha256=t.digest(path/"single.npz"))
            dump(path/"witness.json", meta)
            with self.assertRaisesRegex(ValueError, "K1 replay differs"):
                t.build("test", "unit", [42], reuse_only=True, base=root)


if __name__ == "__main__":
    unittest.main()
