"""CPU-only gradient checks using a tiny tied model."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gradient_probe as g
from attention.test_decision import model, dataset


class GradientTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_sign_zero_and_pooling(self):
        a = g.metrics(1, 1, -1)
        b = g.metrics(4, 4, 4)
        c = g.metrics(1, 0, 0)
        self.assertEqual(a["joint_norm"], 0.)
        self.assertIsNone(c["cosine"])
        result = g.aggregate([dict(parameters=1, **r) for r in (a, b, c)])
        self.assertEqual(result["mean_cosine"], 0)
        self.assertEqual(result["conflict_rate"], .5)
        self.assertAlmostEqual(result["pooled_cosine"], 3/30**.5)
        self.assertIn("1/2", g.render(dict(card=dict(physical_index=3), steps={"0": {"global": result}})))
        with self.assertRaises(ValueError):
            g.metrics(1, 1, 2)

    def test_against_manual(self):
        net = g.joint.ShortJoint(model().bfloat16(), "T1C").train()
        ds = dataset(1)
        (x, pos, ix), y = ds[0][0], ds[1]
        expected = []
        for k in (1, 3):
            net.zero_grad(set_to_none=True)
            for i in range(len(ix)):
                z = net(x[i:i+1], pos[i:i+1], k)
                (g.joint.transfer.loss(z, y[ix[i:i+1]]).sum()/len(ix)).backward()
            expected.append(torch.cat([p.grad.double().flatten() for p in net.parameters()]))
        before = [p.detach().clone() for p in net.parameters()]
        _, _, result = g.compare(net, ds, 0, limit=7)
        self.assertTrue(all(p.grad is None and torch.equal(p,q) for p,q in zip(net.parameters(), before)))
        self.assertEqual(tuple(result), g.ORDER)
        glob = result["global"]
        self.assertEqual(glob["parameters"], len(expected[0]))
        self.assertEqual(result["tied"]["parameters"], net.base.lm_head.weight.numel())
        for name, v in zip(("norm1", "norm3"), expected):
            self.assertAlmostEqual(glob[name], float(v.norm()))
        self.assertAlmostEqual(glob["dot"], float(expected[0] @ expected[1]))
        for key, members in g.REGIONS.items():
            self.assertAlmostEqual(result[key]["dot"], sum(result[m]["dot"] for m in members))
        self.assertAlmostEqual(glob["dot"], sum(result[m]["dot"] for m in g.REGIONS))

    def test_snapshot(self):
        net = g.joint.ShortJoint(model().bfloat16(), "T1C")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"step000.pt"
            torch.save(net.state_dict(), path)
            g.verify_state(net, path)
            with torch.no_grad():
                next(net.parameters()).add_(1.)
            with self.assertRaises(ValueError):
                g.verify_state(net, path)


if __name__ == "__main__":
    unittest.main()
