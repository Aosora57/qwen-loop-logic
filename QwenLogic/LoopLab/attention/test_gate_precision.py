"""CPU regression tests for the five attention output projection paths."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attention_model as model
from test_attention import sample_batch, tiny_lm


def explicit(x, weight, bias, gate, path):
    """Independent head slices, including the extra BF16 rounding of P3BF."""
    def heads(signal):
        return torch.cat([chunk.float() * coeff for chunk, coeff in
                          zip(x.chunk(len(signal), dim=-1), signal, strict=True)], dim=-1)

    if path == "P3BF":
        delta = F.linear(heads(gate - 1).bfloat16(), weight.bfloat16())
        return (F.linear(x, weight, bias).float() + delta.float()).to(x.dtype)
    return F.linear(heads(gate), weight, bias)


class GateProjectionTest(unittest.TestCase):
    def test_fp32_outputs_and_all_gradients(self):
        torch.manual_seed(41)
        x = torch.randn(2, 4, 12, requires_grad=True)
        weight = torch.randn(5, 12, requires_grad=True)
        bias = torch.randn(5, requires_grad=True)
        gate = torch.tensor([0.4, 1., 1.16], requires_grad=True)
        grad = torch.randn(2, 4, 5)
        for path in model.GATE_PATHS:
            with self.subTest(path=path):
                inputs = (x, weight, bias, gate)
                actual = model.gate_project(*inputs, path)
                expected = explicit(*inputs, path)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                grads = torch.autograd.grad(actual, inputs, grad)
                refs = torch.autograd.grad(expected, inputs, grad)
                for got, ref in zip(grads, refs, strict=True):
                    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    def test_known_head_and_projection_counts(self):
        x = torch.tensor([[[1., 2., 3., 4.]]])
        for path in model.GATE_PATHS:
            with self.subTest(path=path), patch.object(F, "linear", wraps=F.linear) as linear:
                out = model.gate_project(x, torch.eye(4), torch.ones(4), torch.tensor([1., 1.5]), path)
                self.assertEqual(out.tolist(), [[[2., 3., 5.5, 7.]]])
                self.assertEqual(linear.call_count, 2 if path in ("P3", "P3BF") else 1)

    def test_bf16_signal_cancellation_and_gradient(self):
        # Two heads cancel in the base projection. A small gate survives only
        # when the product is kept in FP32 or projected as a separate residual.
        x = torch.ones(1, 1, 2, dtype=torch.bfloat16)
        w = torch.tensor([[1., -1.]], dtype=torch.bfloat16)
        for path in model.GATE_PATHS:
            with self.subTest(path=path), torch.autocast("cpu", dtype=torch.bfloat16):
                gate = torch.tensor([1.00025, 1.], requires_grad=True)
                z = model.gate_project(x, w, None, gate, path)
                self.assertEqual(z.dtype, x.dtype)
                self.assertEqual(z.item() == 0, path in ("P0", "P1"))
                z.sum().backward()
                torch.testing.assert_close(gate.grad, torch.tensor([1., -1.]))

    def test_bf16_rounding_and_autocast(self):
        torch.manual_seed(9)
        x = torch.randn(2, 5, 12).bfloat16()
        w = torch.randn(7, 12).bfloat16()
        b = torch.randn(7).bfloat16()
        gate = torch.tensor([0.91, 1.23, 0.99])
        scale = gate.repeat_interleave(4)
        base = F.linear(x, w, b)
        delta = x.float() * (scale - 1)
        expected = {
            "P0": F.linear(x * scale.bfloat16(), w, b),
            "P1": F.linear((x.float() * scale).bfloat16(), w, b),
            "P2": F.linear(x.float() * scale, w.float(), b.float()).bfloat16(),
            "P3": (base.float() + F.linear(delta, w.float())).bfloat16(),
            "P3BF": (base.float() + F.linear(delta.bfloat16(), w).float()).bfloat16(),
        }
        for path in model.GATE_PATHS:
            with self.subTest(path=path), torch.autocast("cpu", dtype=torch.bfloat16):
                result = model.gate_project(x, w, b, gate, path)
                self.assertTrue(torch.equal(result, expected[path]))
                self.assertTrue(torch.is_autocast_enabled("cpu"))


class GateModelTest(unittest.TestCase):
    def test_matching_controls_and_zero_gate_gradients(self):
        x, ends = sample_batch()
        for arm, control in (("E6", "E0"), ("E7", "E5")):
            for path in model.GATE_PATHS:
                with self.subTest(arm=arm, path=path):
                    lm = tiny_lm()
                    net = model.AttentionDamped(lm, arm, path)
                    fixed = model.AttentionDamped(lm, control, path)
                    self.assertNotIn("gate_logits", dict(fixed.named_parameters()))
                    bound = net(x, ends, 3)
                    with torch.no_grad():
                        self.assertTrue(torch.equal(bound, fixed(x, ends, 3)))
                    bound.sum().backward()
                    grad = net.gate_logits.grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertTrue((grad[:3].abs().sum(dim=-1) > 0).all())
                    self.assertEqual(grad[3].abs().max().item(), 0)
                    net.remove_gate_hooks()
                    fixed.remove_gate_hooks()

    def test_full_model_matches_headwise_reference(self):
        x, ends = sample_batch()
        for path in model.GATE_PATHS:
            with self.subTest(path=path):
                net = model.AttentionDamped(tiny_lm(), "E7", path)
                with torch.no_grad():
                    net.gate_logits.uniform_(-0.5, 0.5)
                actual = net(x, ends, 3)
                grad = torch.autograd.grad(actual.sum(), net.gate_logits)[0]
                ref = model.AttentionDamped(tiny_lm(), "E7", "P3BF" if path == "P3BF" else "P2")
                ref.load_state_dict(net.state_dict(), strict=True)
                with patch.object(model, "gate_project", explicit):
                    expected = ref(x, ends, 3)
                ref_grad = torch.autograd.grad(expected.sum(), ref.gate_logits)[0]
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(grad, ref_grad, atol=1e-5, rtol=1e-5)
                net.remove_gate_hooks()
                ref.remove_gate_hooks()

    def test_nonzero_rounds_reload_and_shared_parameters(self):
        x, ends = sample_batch()
        for path in model.GATE_PATHS:
            with self.subTest(path=path):
                lm = tiny_lm()
                net = model.AttentionDamped(lm, "E7", path)
                with torch.no_grad():
                    net.gate_logits[0, 0, 0] = 0.5
                    net.gate_logits[2, 0, 0] = -0.5
                net.trace = []
                out = net(x, ends, 3)
                self.assertEqual(len(net.trace), 30)
                self.assertEqual(len({r["layer_id"] for r in net.trace}), 10)
                self.assertEqual([r["bidirectional"] for r in net.trace], [False]*10 + [True]*20)
                buf = io.BytesIO()
                torch.save(net.state_dict(), buf)
                buf.seek(0)
                state = torch.load(buf, weights_only=True)
                clone = model.AttentionDamped(tiny_lm(3), "E7", path)
                clone.load_state_dict(state, strict=True)
                self.assertTrue(torch.equal(out, clone(x, ends, 3)))
                baseline = model.AttentionDamped(tiny_lm(), "E7")
                baseline.load_state_dict(state, strict=True)
                with torch.no_grad():
                    clone.gate_logits[:3].copy_(clone.gate_logits[:3].flip(0))
                self.assertFalse(torch.equal(out, clone(x, ends, 3)))
                for item in (net, clone, baseline):
                    item.remove_gate_hooks()

    def test_projection_recovery_and_hook_removal(self):
        lm = tiny_lm()
        proj = lm.model.layers[9].self_attn.o_proj
        x = torch.randn(1, 2, proj.in_features)
        expected = proj(x)
        previous = proj.forward
        proj.forward = previous
        for path in model.GATE_PATHS:
            with self.subTest(path=path):
                net = model.AttentionDamped(lm, "E6", path)
                with torch.no_grad():
                    net.gate_logits[0].fill_(1.0)
                self.assertTrue(torch.equal(proj(x), expected))
                with self.assertRaisesRegex(RuntimeError, "abort"):
                    with net._projection(proj, 0, 0):
                        self.assertFalse(torch.equal(proj(x), expected))
                        raise RuntimeError("abort")
                self.assertIsNone(net._active_gate)
                self.assertIs(proj.forward, previous)
                net.remove_gate_hooks()
                net.remove_gate_hooks()
                self.assertFalse(proj._forward_pre_hooks)
                self.assertTrue(torch.equal(proj(x), expected))

    @torch.no_grad()
    def test_intervention_mean_and_replay(self):
        import contextlib
        if __package__:
            from . import intervene
        else:
            import intervene
        x, ends = sample_batch()
        y = torch.tensor([1, 2])
        device = torch.device("cpu")
        batches = ([(x, ends, torch.arange(2))], y, 12)
        for path in ("P0", "P2", "P3BF"):
            with self.subTest(path=path), contextlib.redirect_stdout(io.StringIO()):
                net = intervene.Probe(tiny_lm().bfloat16(), "E7", path)
                net.gate_logits[:, 0, 0] = torch.tensor([-2., 0., 1., 6.])
                gates = intervene.gate_stats(net)["9"]
                self.assertEqual("bf16" in gates, path == "P0")
                original = net(x, ends, 3).numpy()
                expected = torch.stack([net.gate_for(i, 0) for i in range(3)]).mean(0)
                net.intervention = "gate_mean"
                for step in range(3):
                    self.assertTrue(torch.equal(expected, net.gate_for(step, 0)))
                result = intervene.replay(net, batches, device, y.numpy(), original)
                self.assertEqual(result["repeat"]["max_abs_logit_change"], 0)
                self.assertIn("gate_mean", result)
                with self.assertRaisesRegex(ValueError, "differ"):
                    intervene.replay(net, batches, device, y.numpy(), original + 1)
                net.remove_gate_hooks()

    def test_reject_invalid_paths(self):
        lm = tiny_lm()
        for arm, path in (("B0", "P1"), ("B0", "P3BF"), ("E7", "unknown")):
            with self.assertRaises(ValueError):
                model.AttentionDamped(lm, arm, path)


if __name__ == "__main__":
    unittest.main()
