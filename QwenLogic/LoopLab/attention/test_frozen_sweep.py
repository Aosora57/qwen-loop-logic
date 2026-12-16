"""No GPU, local checkpoints or saved outputs required."""
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_sweep as f
from test_attention import tiny_lm, sample_batch


def setup():
    lm = tiny_lm().bfloat16()
    lm.lm_head.weight = lm.model.embed_tokens.weight
    net = f.Frozen(lm, "B0").eval().requires_grad_(False)
    x, ends = sample_batch()
    ends[0] -= 1
    positions = ends[:, None].expand(-1, 7)
    ix = torch.tensor([1, 0])
    ds = ([(x, positions, ix)], torch.tensor([1, 3]), int((ends+1).sum()))
    return net, ds


class FrozenTest(unittest.TestCase):
    def test_two_updates(self):
        for beta, expected in ((0., 2.25), (0.5, 2.5)):
            calls = []
            def block(x):
                calls.append(float(x))
                return 2*x
            result = f.iterate(torch.tensor(1., dtype=torch.bfloat16), block, beta)
            self.assertEqual(calls, [1., 1.5])
            self.assertEqual(result.dtype, torch.bfloat16)
            self.assertEqual(float(result), expected)

    def test_shared_block_and_positions(self):
        net, ds = setup()
        x, pos, _ = ds[0][0]
        actual = []
        with ExitStack() as stack:
            for i, layer in enumerate(net.base.model.layers):
                hook = layer.register_forward_hook(lambda m, args, out, i=i: actual.append(i))
                stack.callback(hook.remove)
            for name, spec in f.plan():
                with self.subTest(name=name):
                    actual.clear()
                    net.window = spec
                    net(x, pos, 2)
                    a, b = spec["start"], spec["end"]+1
                    self.assertEqual(actual, list(range(b))+list(range(a, 28)))
            actual.clear()
            net(x, pos, 1)
            self.assertEqual(actual, list(range(28)))
        self.assertEqual(f.WINDOWS, {4: (6, 12, 18), 10: (3, 9, 15)})
        self.assertEqual(Counter(c[0] for c in f.contrasts()), dict(vs_B0=12, momentum=6, position=12, width=6))
        for kind, left, right in f.contrasts():
            if kind == "width":
                a, b = (dict(f.plan())[n] for n in (left, right))
                self.assertEqual(a["start"] + a["end"], b["start"] + b["end"])

    def test_sweep_and_strict_replay(self):
        net, ds = setup()
        arrays = dict(groups=np.arange(2), gold=ds[1].numpy())
        x, pos, ix = ds[0][0]
        original = f.dt.Decision(net.base, "B0").eval().requires_grad_(False)(x, pos)[ix].numpy()
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "K1"):
                f.sweep(net, ds, arrays, original+1)
            results = f.sweep(net, ds, arrays, original)
        self.assertEqual(arrays["logits"].shape, (13, 2, 4))
        self.assertEqual(results["B0"]["layer_tokens"], 28*x.numel())
        self.assertEqual(results["w4_early_euler"]["layer_tokens"], 32*x.numel())
        self.assertEqual(results["w10_late_heavy_ball"]["layer_tokens"], 38*x.numel())
        contrasts = f.compare(arrays)
        for c in contrasts:
            self.assertAlmostEqual(c["bootstrap"]["pp"], 50*(c["fixed"]-c["spoiled"]))
        meta = dict(results=results, comparisons=contrasts, source_run="unit", seed=42, n=2, stems=2)
        json.dumps(meta, allow_nan=False)
        self.assertIn("w4_middle_heavy_ball", f.render(meta))

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(f.dt.tr, "ATT_DIR", Path(temp)):
            out = f.output_folder("new", "source", 42)
            self.assertEqual(out, Path(temp)/"new/B0/s42")
            with self.assertRaises(FileExistsError):
                f.output_folder("new", "source", 42)
            for name in ("source", "..", "a/b", "reference"):
                with self.assertRaises(ValueError):
                    f.output_folder(name, "source", 42)


if __name__ == "__main__":
    unittest.main()
