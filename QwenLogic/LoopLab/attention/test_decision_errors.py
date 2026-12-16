"""Small in-memory tests, without touching any experiment files."""
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_errors as de


class DecisionErrorsTest(unittest.TestCase):
    def test_ranks_and_extreme_confidence(self):
        row = de.scores([[0, 0, 0, 0], [0, 1000, 0, 0]], np.array([1, 0]))
        self.assertEqual(row["rank"].tolist(), [2, 2])
        self.assertTrue(np.isfinite(row["nll"]).all())
        self.assertEqual(de.confidence_row(row)[3], "—")
        row["confidence"] = np.array([.99, .990001])
        self.assertEqual(de.confidence_row(row)[5], 1)

    def test_transitions(self):
        before = dict(rank=np.array([1, 2, 1, 4]), nll=np.ones(4), brier=np.ones(4))
        after = dict(rank=np.array([1, 1, 2, 3]), nll=np.array([1., 0., 3., 4.]),
                     brier=np.array([.5, 0., 1.5, 1.]))
        rows = de.transitions(before, after, np.array([False, True, False, True]))
        self.assertEqual([r[1] for r in rows], [1, 1, 1, 1, 4])
        self.assertEqual(rows[1][2:5], [1, 1, 1])
        self.assertEqual(rows[2][2:5], [1, 0, 0])
        self.assertEqual(rows[1][-2:], ["-0.250000", "-0.250000"])
        self.assertEqual(rows[-1][-2:], ["+1.000000", "-0.250000"])

    def test_read_only_and_tamper(self):
        files, hashes = {}, {}
        def add(name, data):
            files[name] = data
            hashes[name] = hashlib.sha256(data).hexdigest()
        add("index.csv", b"split,id,gold\ndev,q,A\n")
        digest = hashes["index.csv"]
        key = dict(run_id="unit", arm="B0", seed=42)
        ev = dict(**key, split="dev", budgets=[1], eval_index_sha256=digest,
                  validation=dict(budget_order=[1]))
        add("eval_dev.json", json.dumps(ev).encode())
        def scores(q, gold):
            buf = io.BytesIO()
            np.savez(buf, ids=[q], gold=[gold], logits=np.zeros((1, 1, 4), dtype=np.float32))
            add("dev.npz", buf.getvalue())
        scores("q", 0)
        summary = dict(run_id="unit", split="dev", n=1, arms=["B0"], seeds=[42],
                       validation=dict(manifest=dict(eval_index_sha256=digest)),
                       resources={"B0": [dict(**key, sha256=hashes)]},
                       metrics={"B0": {"1": dict(correct_each=[1], nll=np.log(4), brier=.75)}})
        def load():
            return de.load("unit", "tag", index=Path("index.csv"))
        with patch.object(Path, "read_bytes", lambda p: files[p.name]), \
             patch.object(Path, "read_text", lambda p, enc: json.dumps(summary)):
            self.assertIn("B0 | 42 | 1", de.render(*load(), "tag"))
            files["dev.npz"] += b"bad"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load()
            for q, gold in [("bad", 0), ("q", 1)]:
                scores(q, gold)
                with self.assertRaisesRegex(ValueError, "IDs or gold"):
                    load()


if __name__ == "__main__":
    unittest.main()
