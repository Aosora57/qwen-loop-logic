"""S1A and S1S. Unit-scale FP32 query/value corrections in the shared ten layers.

See https://arxiv.org/pdf/2610.40325 §3.3 and Appendix F.1, Definition 11.
The placement and matched shared rank-16 control are specific to this experiment.
"""
from contextlib import contextmanager, ExitStack
import math

import torch
from torch import nn
import torch.nn.functional as F

from attention.decision import ARMS as DECISION_ARMS, Decision


ARMS = {
    "S1A": dict(DECISION_ARMS["E0"], rank=4, slots=4, adapter_scale=1.0),
    "S1S": dict(DECISION_ARMS["E0"], rank=16, slots=1, adapter_scale=1.0),
}
MODES = ("normal", "off", "first", "last", "swap23", "reverse", "drop1", "drop2", "drop3", "mean")


class Specialized(Decision):
    """Inactive slots have zero data gradient but still see AdamW momentum and decay."""

    def __init__(self, lm, arm):
        if arm not in ARMS:
            raise ValueError(f"Unknown specialization arm: {arm}")
        super().__init__(lm, "E0")
        self.arm, self.spec = arm, ARMS[arm]
        self._adapter_mode = "normal"
        self.projection_observer = None
        slots, rank = self.spec["slots"], self.spec["rank"]
        for name in ("q", "v"):
            projections = [getattr(layer.self_attn, name + "_proj") for layer in self._middle_layers()]
            if len({tuple(p.weight.shape) for p in projections}) != 1:
                raise ValueError("Expected matching middle projection shapes")
            out_dim, in_dim = projections[0].weight.shape
            opts = dict(device=projections[0].weight.device, dtype=torch.float32)
            a = nn.Parameter(torch.empty(len(projections), slots, rank, in_dim, **opts))
            b = nn.Parameter(torch.zeros(len(projections), slots, out_dim, rank, **opts))
            nn.init.kaiming_uniform_(a.view(-1, in_dim), a=math.sqrt(5))
            self.register_parameter(f"adapter_{name}_A", a)
            self.register_parameter(f"adapter_{name}_B", b)

    @contextmanager
    def intervention(self, mode):
        if mode not in MODES:
            raise ValueError(f"Invalid intervention for {self.arm}: {mode}")
        previous = self._adapter_mode
        self._adapter_mode = mode
        try:
            yield self
        finally:
            self._adapter_mode = previous

    def route(self, step, total):
        mode = self._adapter_mode
        if not 0 <= step < total <= 4:
            raise ValueError("Invalid pass or budget")
        if mode == "off" or mode == f"drop{step + 1}":
            return ()
        if self.arm == "S1S" or mode == "first":
            return (0,)
        if mode == "mean":
            return tuple(range(total))
        if mode == "last":
            return (total - 1,)
        if mode == "reverse":
            return (total - 1 - step,)
        if mode == "swap23" and total >= 3 and step in (1, 2):
            return (3 - step,)
        return (step,)

    def _correction(self, layer, name, slots):
        a = getattr(self, f"adapter_{name}_A")
        b = getattr(self, f"adapter_{name}_B")

        def add_delta(module, inputs, output):
            with torch.autocast(device_type=output.device.type, enabled=False):
                x = inputs[0].float()
                # Mean of the active BA products, never a product of mean factors.
                pieces = [F.linear(F.linear(x, a[layer, i]), b[layer, i]) for i in slots]
                delta = pieces[0] if len(slots) == 1 else torch.stack(pieces).mean(0)
                delta = delta * self.spec["adapter_scale"]
                corrected = (output.float() + delta).to(output.dtype)
                if self.projection_observer is not None:
                    self.projection_observer(layer, name, output, delta, corrected)
                return corrected
        return add_delta

    def loop_step(self, h, pe, pos, ends, step, total, damp=True):
        slots = self.route(step, total)
        with ExitStack() as stack:
            if slots:
                for offset, layer in enumerate(self._middle_layers()):
                    for name in ("q", "v"):
                        proj = getattr(layer.self_attn, name + "_proj")
                        hook = proj.register_forward_hook(self._correction(offset, name, slots), prepend=True)
                        stack.callback(hook.remove)
            return super().loop_step(h, pe, pos, ends, step, total, damp)
