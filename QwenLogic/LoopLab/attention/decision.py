"""Matched decision readouts. Positions are extract.prepare's seven inclusive endpoints."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention_model import AttentionDamped
from common import loss
import extract


WIDTH = 256


def _spec(head="letter", loop=False, tree=None, ranking_weight=0.0, joint=False):
    return dict(head=head, single=not loop, tree=tree, ranking_weight=ranking_weight,
                joint_budgets=[1, 3] if joint else [], selection_budget=3 if loop else 1,
                budgets=[1, 2, 3, 4] if loop else [1])


ARMS = {"B0": _spec(), "E0": _spec(loop=True), "R3B": _spec(loop=True, joint=True)}
for suffix, loop in (("", False), ("L", True)):
    for arm, head in (("R1A", "dot"), ("R1B", "cosine"), ("R1C", "residual")):
        ARMS[arm + suffix] = _spec(head, loop)
    ARMS["R3A" + suffix] = _spec(loop=loop, ranking_weight=0.1)
    for mode in ("R2A", "R2B"):
        ARMS[mode + suffix] = _spec(loop=loop, tree=mode)
for arm, loop in (("R2C", False), ("R2D", True)):
    ARMS[arm] = _spec("dot", loop, "R2C")
    ARMS[arm + "C"] = _spec("cosine", loop, "R2C")


def make_batches(rows, tok, device, tree_mode=None, limit=9500):
    """Identical batch membership to attention_model.make_batches, even for neutral tree prompts."""
    canonical = extract.prepare(rows, tok)
    lengths = [len(ids) for ids, _ in canonical]
    seq = canonical
    if tree_mode == "R2C":
        from attention import tree
        seq = tree.prepare(rows, tok, tree_mode)
    if len(seq) != len(rows):
        raise ValueError("Wrong number of prepared rows")
    for ids, pos in seq:
        if (len(pos) != 7 or pos[0] < 0 or pos[-1] != len(ids) - 1 or
                pos[0] > pos[1] or any(a >= b for a, b in zip(pos[1:], pos[2:]))):
            raise ValueError(f"Invalid prompt endpoints: {pos}")
    groups = []
    for i in sorted(range(len(rows)), key=lengths.__getitem__):
        if not groups or (len(groups[-1]) + 1) * lengths[i] > limit:
            groups.append([])
        groups[-1].append(i)
    items = []
    for group in groups:
        length = max(len(seq[i][0]) for i in group)
        x = [seq[i][0] + [0] * (length - len(seq[i][0])) for i in group]
        pos = [seq[i][1] for i in group]
        items.append(tuple(torch.tensor(a, device=device) for a in (x, pos, group)))
    y = torch.tensor([r["answer"] for r in rows], device=device)
    return items, y, sum(len(ids) for ids, _ in seq)


class OptionHead(nn.Module):
    """The final decision token queries the four option endpoints with shared projections."""
    def __init__(self, hidden, kind):
        super().__init__()
        self.kind = kind
        self.query = nn.Linear(hidden, WIDTH, bias=False)
        self.key = nn.Linear(hidden, WIDTH, bias=False)
        if kind == "cosine":
            self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        elif kind == "residual":
            self.alpha = nn.Parameter(torch.tensor(0.1))
        elif kind != "dot":
            raise ValueError(kind)

    def forward(self, decision, options, letters=None):
        q = self.query(decision).unsqueeze(1)
        keys = self.key(options)
        if self.kind == "cosine":
            scale = self.log_scale.clamp(max=math.log(100.0)).exp()
            return scale * F.cosine_similarity(q, keys, dim=-1)
        scores = (q * keys).sum(-1) / math.sqrt(WIDTH)
        return letters + self.alpha * scores if self.kind == "residual" else scores


class Decision(AttentionDamped):
    def __init__(self, lm, arm):
        spec = ARMS[arm]
        super().__init__(lm, "B0" if spec["single"] else "E0", gate_path="P0")
        self.arm, self.spec = arm, spec
        self.head = None if spec["head"] == "letter" else OptionHead(self.hidden_size, spec["head"])
        self.check_tied()

    def check_tied(self):
        if self.base.lm_head.weight is not self.base.model.embed_tokens.weight:
            raise ValueError("Qwen embedding and LM head must share one parameter")

    def forward(self, x, positions, k=1):
        k = self._check_budget(k)
        mode = self.spec["tree"]
        if mode:
            from attention import tree
            h = tree.forward_hidden(self.base, x, positions, k, mode)
        elif self.head is None:
            # Preserve the native letter path, including projection order and rounding.
            return super().forward(x, positions[:, -1], k)
        else:
            h, pe, pos = self.prefix(x)
            for step in range(k):
                h = self.loop_step(h, pe, pos, positions[:, -1], step, k)
            h = self.segment(h, 19, 28, pe, pos)
        rows = torch.arange(len(x), device=x.device)
        decision = self.base.model.norm(h[rows, positions[:, -1]])
        if self.head is not None:
            options = self.base.model.norm(h[rows[:, None], positions[:, 2:6]])
        with torch.autocast(device_type=x.device.type, enabled=False):
            letters = None
            if self.spec["head"] in ("letter", "residual"):
                letters = decision.float() @ self.base.lm_head.weight[32:36].float().T
            if self.head is None:
                return letters
            return self.head(decision.float(), options.float(), letters)


def objective(logits, gold, ranking_weight):
    z = logits.float()
    result = loss(z, gold)
    if ranking_weight:
        correct = z.gather(1, gold[:, None]).squeeze(1)
        wrong = z.masked_fill(F.one_hot(gold, 4).bool(), -torch.inf).max(-1).values
        result = result + ranking_weight * F.softplus(wrong - correct)
    return result
