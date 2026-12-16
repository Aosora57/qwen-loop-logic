"""Synthetic dev data for the five-seed report. No experiment files are used."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_report as v


def fixture(seeds):
    rows = [dict(example_id=str(i), answer=0, stem_group=i//2) for i in range(8)]
    text = dict(tokens=np.arange(8)+20, conditions=np.arange(8)%3, question=np.repeat("其他", 8))
    scores = {}
    for name, bit in (("B0", 4), ("K1", 2), ("K2", 2), ("K3", 1)):
        def sample(seed):
            z = np.zeros((8, 4), np.float32)
            z[:, 0] = ((np.arange(8) & bit) > 0)
            z[:, 1] = .5
            if seed in v.NEW and name == "K3":
                z[0, 0] = 1
            return v.ranks.rank_scores(z, np.zeros(8, dtype=int))
        scores[name] = v.ranks.stack([sample(s) for s in seeds])
    resources = {}
    for arm in v.SOURCES:
        ks = [1] if arm == "B0" else [1, 2, 3]
        timings = {str(k): dict(ms_per_sample=k, seconds=8*k/1000, batch_count=1, peak_gib=1) for k in ks}
        resources[arm] = [dict(arm=arm, run_id="demo", seed=s, chosen=2, train_peak_gib=10, train_seconds=5,
                                layer_tokens=20, params=100, eval_peak_gib=1, train_card=3, eval_card=4,
                                latency=timings, history=[dict(dev=dict(correct=4, nll=1., brier=.5))]*3)
                          for s in seeds]
    return rows, text, scores, resources


class ValidationTest(unittest.TestCase):
    def test_events(self):
        seeds = v.OLD+v.NEW
        rows, text, scores, _ = fixture(seeds)
        codes, events = v.events(scores)
        np.testing.assert_array_equal(codes[0], np.arange(8))
        self.assertEqual(codes[:, 0].tolist(), [0, 0, 0, 1, 1])
        result = v.consensus(seeds, events)
        self.assertEqual(result["42–46"]["001"]["all"], 1)
        self.assertEqual(result["42–46"]["001"]["at_least"]["2"], 2)
        self.assertEqual(result["45–46"]["001"]["all"], 2)
        self.assertEqual(result["42–44"]["001"]["union"], 1)
        items = list(v.memberships(rows, seeds, text, events))
        first = next(r for r in items if r["event"] == "001" and r["id"] == "0")
        self.assertEqual(first["seeds"], "45,46")
        self.assertEqual(first["count"], 2)
        self.assertEqual(next(v.per_item(rows, seeds, scores, text, codes))["BLD"], "000")

    def test_cohorts(self):
        seeds = v.OLD+v.NEW
        rows, _, scores, resources = fixture(seeds)
        groups = np.array([r["stem_group"] for r in rows])
        result = v.by_seed(seeds, scores, groups, resources)
        self.assertEqual(result["42–44"]["paired"]["K3-B0"]["net"], 0)
        self.assertEqual(result["45–46"]["paired"]["K3-B0"]["net"], 2)
        self.assertEqual(result["42–46"]["paired"]["K3-B0"]["net"], 2)
        self.assertEqual(result["45–46"]["decomposition"]["counts"]["001"], 4)
        self.assertEqual(result["42–46"]["metrics"]["K3"]["correct_each"], [4, 4, 4, 5, 5])
        self.assertEqual(result["46"]["epoch3"]["T1C"]["correct"], 4)

    def test_report(self):
        seeds = v.OLD+v.NEW
        rows, text, scores, resources = fixture(seeds)
        shared = dict(protocol={}, validation={})
        with TemporaryDirectory() as folder, patch.object(v, "load", return_value=(rows, scores, resources, shared)), \
                patch.object(v.features, "aligned_rows"), patch.object(v.features, "text_features", return_value=text):
            out = Path(folder)/"report"
            result = v.build("u001", out)
            self.assertEqual(result["profiles"]["001"]["n"], 2)
            self.assertEqual(result["profiles"]["001"]["tokens"], 20.5)
            self.assertEqual(result["primary_seeds"], [45, 46])
            self.assertEqual(len((out/"predictions.csv").read_text().splitlines()), 1+8*5)
            self.assertEqual(v.read(out/"summary.json")["output_sha256"]["report.md"], v.digest(out/"report.md"))
            with self.assertRaises(FileExistsError):
                v.build("u001", out)

    def test_snapshot_integrity(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"probes"
            out.mkdir()
            checkpoints = []
            source = dict(script_sha256=v.digest(v.HERE/"gradient_capture.py"), config_sha256="cfg")
            for step in (0, 400, 801):
                path = out/f"step{step:03d}.pt"
                path.write_bytes(b"abc")
                row = dict(step=step, file=path.name, sha256=v.digest(path), bytes=3, seconds=1.)
                v.ranks.write(path.with_suffix(".json"), dict(**row, **source))
                checkpoints.append(row)
            card = dict(physical_index=3, uuid=v.joint.GPU3)
            meta = dict(run_id="u001", seed=46, arm="T1C", steps=[0,400,801], checkpoints=checkpoints,
                        dtype="bfloat16", train_sha256="train", card=card, capture_seconds=3., **source)
            v.ranks.write(out/"summary.json", meta)
            ref = dict(train_card=3, train_gpu=card["uuid"], sha256={"config.json":"cfg", "train.json":"train"})
            self.assertEqual(v.capture(Path(folder), "u001", 46, ref), meta)
            (out/"step400.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                v.capture(Path(folder), "u001", 46, ref)

    def test_lock(self):
        with TemporaryDirectory() as folder:
            lock = Path(folder)/"ulock02"
            lock.mkdir()
            (lock/"lock.json").write_text("{}")
            with self.assertRaises(ValueError):
                v.locked(Path(folder))


if __name__ == "__main__":
    unittest.main()
