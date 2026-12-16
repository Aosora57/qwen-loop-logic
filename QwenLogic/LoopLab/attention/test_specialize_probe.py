"""Frozen specialization probe checks on a tiny CPU model."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import specialize_probe as probe
from attention.test_decision import model, dataset


class ProbeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_matrices_shared_and_specialized(self):
        for arm in probe.ARMS:
            net = probe.Specialized(model(), arm)
            with torch.no_grad():
                net.adapter_q_B.normal_()
                net.adapter_v_B.normal_()
            m = probe.matrices(net)
            delta = []
            for step in range(3):
                slot = net.route(step, 3)[0]
                delta.append(torch.cat([(getattr(net, f"adapter_{n}_B")[:, slot].double()
                                         @ getattr(net, f"adapter_{n}_A")[:, slot].double()).flatten()
                                        for n in "qv"]))
            x = torch.stack(delta).detach()
            np.testing.assert_allclose(m["all"]["frobenius"], x.norm(dim=1).numpy())
            unit = torch.nn.functional.normalize(x)
            np.testing.assert_allclose(m["all"]["cosine"], (unit @ unit.T).numpy(), atol=1e-10)

    def test_padding_and_rounding(self):
        x = torch.ones(1, 2, 2, dtype=torch.bfloat16)
        delta = torch.tensor([[[1e-4, .02], [1., 1.]]])
        valid = torch.tensor([[True, False]])
        stats = probe.moments(x, (x.float() + delta).bfloat16(), valid, delta)
        m = probe.effect(stats.numpy(), True)
        self.assertEqual(m["retained"], .5)
        self.assertEqual((m["coordinates"], m["changed"]), (2, 1))

    @torch.no_grad()
    def test_trajectory(self):
        net = probe.Specialized(model(), "S1A").eval()
        ds = dataset(1)
        x, pos, _ = ds[0][0]
        for on in (False, True):
            if on:
                net.adapter_q_B.normal_(0, .04)
                net.adapter_v_B.normal_(0, .04)
            values, totals = probe.trajectory(net, ds)
            np.testing.assert_array_equal(values["logits"][:, 3], net(x, pos, 3).numpy())
            self.assertFalse(np.array_equal(values["logits"][:, 1], net(x, pos, 1).numpy()))
            self.assertIsNone(net.projection_observer)
            m = probe.summarize(values, totals)
            self.assertEqual(m["rounds"][0]["q"]["coordinates"], 13 * 32 * 10)
            for key in probe.COMPONENTS:
                self.assertEqual(m["rounds"][0][key]["changed"] > 0, on)
            self.assertEqual(m["layers"][1]["10"]["ffn"]["coordinates"], 13 * 32)
            result = dict(arm="S1A", seed=42, n=2, chosen=1, matrices=probe.matrices(net), **m)
            self.assertIn("独立 K1", probe.markdown(result))
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
