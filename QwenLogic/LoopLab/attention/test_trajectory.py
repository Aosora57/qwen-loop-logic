"""CPU-only tests for frozen trajectories, masking and matched integration."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trajectory as t
from test_attention import sample_batch, tiny_lm


class TrajectoryTest(unittest.TestCase):
    def test_midpoint_calls_and_formula(self):
        calls = []
        def block(x):
            calls.append(float(x))
            return x * 2
        out = t.midpoint(torch.tensor(1.), block)
        self.assertEqual(calls, [1., 1.25, 1.625, 2.03125])
        self.assertEqual(float(out), 1.625 ** 2)

    def test_masked_attention_and_padding(self):
        x = torch.zeros(2, 10, 3)
        x[:, -2:] = 100
        parts = torch.arange(8)
        entropy, mass = t.attention_stats(x, x, 1, parts, True)
        self.assertAlmostEqual(float(entropy), np.log(8), places=5)
        self.assertTrue(torch.equal(mass, torch.full_like(mass, 1/8)))
        _, mass = t.attention_stats(x, x, 1, parts, False)
        self.assertEqual(mass.triu(1).sum(), 0)
        self.assertTrue(torch.allclose(mass.sum(1), torch.ones(8)))
        mask = torch.arange(10)[None, :, None] < 8
        a = torch.ones(1, 10, 3)
        b = a * 2
        b[:, -2:] = 1000
        torch.testing.assert_close(t.state_stats(a, b, mask), torch.tensor([[2., 1., 1., 1.]]))

    @torch.no_grad()
    def test_full_trace(self):
        device = torch.device("cpu")
        x, ends = sample_batch(length=10)
        ends[0] = 7
        ix = torch.tensor([1, 0])
        batches = ([(x, ends, ix)], torch.tensor([1, 0]), 18)
        for arm in t.SOURCES:
            with self.subTest(arm=arm):
                path = "P2" if arm in ("E5", "E7") else "P0"
                net = t.model.AttentionDamped(tiny_lm().bfloat16(), arm, path).eval()
                if net.use_gate:
                    net.gate_logits.uniform_(-0.01, 0.01)
                arrays = dict(ids=np.array(["a","b"]), gold=np.array([1, 0]), groups=np.arange(2))
                z = net(x, ends, 3)[ix].numpy()
                samples = [(x[1].tolist(), np.arange(10).clip(max=7))]
                t.trace(net, batches, device, samples, arrays, z)
                info = t.summarize(arrays)
                self.assertTrue(np.array_equal(arrays["logits"][:, 3], z))
                self.assertEqual(info["masks"], list("CCC" if arm == "E0" else "CBB"))
                np.testing.assert_allclose(arrays["interaction"].sum(-1), 1, atol=1e-5)
                self.assertEqual(arrays["interaction"][0, 0, :, 1, 2].sum(), 0)
                if arm != "E0":
                    self.assertGreater(arrays["interaction"][0, 1, :, 1, 2].sum(), 0)
                record = dict(source_run="unit", arm=arm, seed=42, n=2, trajectory=info)
                if arm == "E0":
                    with patch.object(net, "loop_step", wraps=net.loop_step) as step:
                        t.midpoint_forward(net, x, ends)
                        self.assertEqual(step.call_count, 4)
                    z4 = net(x, ends, 4)[ix].numpy()
                    record["integration"] = t.integration(net, batches, device, arrays, z4)
                    for name in ("euler", "midpoint"):
                        record["integration"][name]["timing"]["peak_gib"] = 0
                    with self.assertRaisesRegex(ValueError, "K3 endpoint"):
                        t.trace(net, batches, device, samples, arrays, z + 1)
                json.dumps(record, allow_nan=False)
                self.assertIn("K=3", t.markdown(record))
                net.remove_gate_hooks()


if __name__ == "__main__":
    unittest.main()
