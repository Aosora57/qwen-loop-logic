"""CPU-only tests of Q/V specialization and interventions."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention.decision import Decision
from attention.specialize import ARMS, Specialized
from attention.test_decision import dataset, model

NAMES = ["adapter_q_A", "adapter_q_B", "adapter_v_A", "adapter_v_B"]


class SpecializationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x, cls.pos, _ = dataset()[0][0]

    @torch.no_grad()
    def test_zero_init_and_shapes(self):
        for arm in ARMS:
            lm = model()
            base = Decision(lm, "E0").eval()
            net = Specialized(lm, arm).eval()
            net.check_tied()
            self.assertEqual([n for n, p in net.named_parameters() if not n.startswith("base.")], NAMES)
            self.assertEqual(net.adapter_q_A.shape[:3], (10, net.spec["slots"], net.spec["rank"]))
            self.assertEqual(sum(getattr(net, n).numel() for n in NAMES), 10 * 16 * (32 + 32 + 32 + 16))
            self.assertTrue(all(p.requires_grad for p in net.parameters()))
            for k in range(1, 5):
                self.assertTrue(torch.equal(net(self.x, self.pos, k), base(self.x, self.pos, k)))
            net.adapter_q_B.normal_(0, .05)
            net.adapter_v_B.normal_(0, .05)
            with net.intervention("off"):
                self.assertTrue(torch.equal(net(self.x, self.pos, 3), base(self.x, self.pos, 3)))
            self.assertFalse(torch.equal(net(self.x, self.pos, 3), base(self.x, self.pos, 3)))

    def test_gradients(self):
        for arm in ARMS:
            net = Specialized(model(), arm)
            net(self.x, self.pos, 3).sum().backward()
            for name in ("q", "v"):
                a, b = getattr(net, f"adapter_{name}_A"), getattr(net, f"adapter_{name}_B")
                self.assertEqual(a.grad.abs().max(), 0)
                self.assertGreater(getattr(net.base.model.layers[9].self_attn, name + "_proj").weight.grad.abs().max(), 0)
                self.assertEqual((b.grad.abs().sum((0, 2, 3)) > 0).tolist(),
                                 [True, True, True, False] if arm == "S1A" else [True])
                with torch.no_grad():
                    b.normal_(0, .02)
            net.zero_grad(set_to_none=True)
            net(self.x, self.pos, 4).sum().backward()
            for name in NAMES:
                grad = getattr(net, name).grad
                self.assertTrue(torch.isfinite(grad).all() and (grad.abs().sum((2, 3)) > 0).all())

    @torch.no_grad()
    def test_routing_and_reload(self):
        net = Specialized(model(), "S1A").eval()
        net.adapter_q_B.normal_(0, .04)
        net.adapter_v_B.normal_(0, .04)
        buf = io.BytesIO()
        torch.save(net.state_dict(), buf)
        buf.seek(0)
        state = torch.load(buf, weights_only=True)
        copy = Specialized(model(), "S1A").eval()
        copy.load_state_dict(state, strict=True)
        copy.check_tied()
        self.assertTrue(torch.equal(net(self.x, self.pos, 3), copy(self.x, self.pos, 3)))
        shared = Specialized(model(), "S1S")
        with self.assertRaises(RuntimeError):
            shared.load_state_dict(state, strict=True)
        routes = dict(normal=[0,1,2], first=[0,0,0], last=[2,2,2], swap23=[0,2,1], reverse=[2,1,0],
                      off=[None]*3, drop1=[None,1,2], drop2=[0,None,2], drop3=[0,1,None])
        for mode, route in routes.items():
            for name in NAMES:
                dest = getattr(copy, name)
                for j, slot in enumerate(route):
                    if slot is None:
                        dest[:, j].zero_()
                    else:
                        dest[:, j].copy_(getattr(net, name)[:, slot])
            with net.intervention(mode):
                actual = net(self.x, self.pos, 3)
            self.assertTrue(torch.equal(actual, copy(self.x, self.pos, 3)), mode)
        for k in range(1, 5):
            with net.intervention("last"):
                self.assertEqual(net.route(0, k), (k-1,))
            with net.intervention("mean"):
                self.assertEqual(net.route(0, k), tuple(range(k)))
        with self.assertRaises(ValueError), net.intervention("bad"):
            pass

    def test_bfloat16_and_mean_product(self):
        net = Specialized(model().bfloat16(), "S1A")
        x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        for name in ("q", "v"):
            proj = getattr(net.base.model.layers[9].self_attn, name + "_proj")
            a, b = getattr(net, f"adapter_{name}_A"), getattr(net, f"adapter_{name}_B")
            with torch.no_grad():
                b.normal_(0, .05)
            self.assertEqual(a.dtype, torch.float32)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                original = proj(x)
                out = net._correction(0, name, (0,1,2))(proj, (x,), original)
                self.assertTrue(torch.is_autocast_enabled("cpu"))
            ref = (original.float() + x.float() @ (b[0,:3] @ a[0,:3]).mean(0).T).bfloat16()
            self.assertEqual(out.dtype, original.dtype)
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
            out.sum().backward()
            self.assertGreater(a.grad[:, 2].abs().max(), 0)
            self.assertEqual(a.grad[:, 3].abs().max(), 0)

    @torch.no_grad()
    def test_cleanup_on_failure(self):
        net = Specialized(model(), "S1A")
        net.adapter_q_B.normal_(0, .06)
        ref = net(self.x, self.pos, 3)
        layers = net.base.model.layers
        def counts():
            return [len(getattr(l.self_attn, name)._forward_hooks) for l in layers for name in ("q_proj", "v_proj")]
        before = counts()
        with net.intervention("off"):
            with patch.object(layers[12], "forward", side_effect=RuntimeError("probe")):
                with self.assertRaisesRegex(RuntimeError, "probe"), net.intervention("reverse"):
                    net(self.x, self.pos, 3)
            self.assertEqual(net._adapter_mode, "off")
        self.assertEqual(counts(), before)
        self.assertTrue(torch.equal(ref, net(self.x, self.pos, 3)))


if __name__ == "__main__":
    unittest.main()
