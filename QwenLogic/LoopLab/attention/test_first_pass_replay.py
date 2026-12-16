"""Tiny CPU-only T3 regression checks."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import first_pass_replay as t
from attention.test_decision import dataset, model


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_two_calls_including_bypass(self):
        for step in (0., .05, .10, .20):
            calls = []
            def block(x):
                calls.append(float(x))
                return 2*x
            self.assertAlmostEqual(float(t.first_pass(torch.tensor(1.), block, step)), 2.+2*step, places=6)
            self.assertEqual(calls, [1., 2.])

    def test_full_replay(self):
        for dtype in (torch.bfloat16, torch.float32):
            lm = model().to(dtype)
            net = t.Replay(lm, "B0").eval().requires_grad_(False)
            ds = dataset(1)
            arrays = dict(groups=np.arange(2), gold=ds[1].numpy())
            original = t.dt.predict(t.dt.Decision(lm, "B0"), ds, 1)[0].numpy()
            with redirect_stdout(io.StringIO()):
                costs = t.replay(net, ds, arrays, original+1.)
            np.testing.assert_array_equal(arrays["logits"][0], original)
            np.testing.assert_array_equal(arrays["logits"][2], original)
            frozen = t.frozen.Frozen(lm, "B0")
            frozen.window = t.WINDOW
            np.testing.assert_array_equal(arrays["logits"][1], t.dt.predict(frozen, ds, 2)[0].numpy())
            self.assertEqual(costs["B0"]["layer_tokens"], 14*28)
            self.assertEqual(costs["first05"]["layer_tokens"], 14*32)
            results, comps = t.analyze(arrays, costs, smoke=False)
            self.assertEqual(len(comps), 8)
            self.assertEqual(results["bypass"]["same_prediction"], 1.)
            self.assertEqual(results["bypass"]["events"], {"001": 0, "110": 0})
            self.assertEqual(comps[1]["bootstrap"]["ci95"], [0., 0.])
            meta = dict(results=results, comparisons=comps, n=2, stems=2, smoke=False,
                        environment=dict(device="cpu"), precision=dict(base=str(dtype)),
                        archive_comparison=t.logit_change(original, original+1.), seed=42, source_run="u")
            json.dumps(meta, allow_nan=False)
            self.assertIn("CPU", t.render(meta))

    def test_exclude_padding(self):
        baseline = torch.ones(1, 3, 2)
        z = baseline.clone()
        z[:, 2] = 100
        actual = t.drift(z, baseline, torch.tensor([1]))
        torch.testing.assert_close(actual, torch.tensor([[1., 0., 0., 2**.5, 0.]]))

    def test_cli(self):
        args = ["--run-id", "t3"]
        self.assertFalse(t.parse(args).cpu)
        self.assertEqual(t.parse(args+["--cpu", "--smoke"]).limit, 8)
        with redirect_stderr(io.StringIO()):
            for extra in (["--cpu", "--limit", "8"], ["--smoke"], ["--cpu", "--smoke", "--limit", "70"]):
                with self.assertRaises(SystemExit):
                    t.parse(args+extra)


if __name__ == "__main__":
    unittest.main()
