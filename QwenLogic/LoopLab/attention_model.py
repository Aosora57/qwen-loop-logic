"""Qwen3-0.6B 中间十层共享权重循环的注意力实验模型（B0/E0–E7）。

结构沿用 inner.Damped：
  第 1–9 层（0 起始 [0:9]）前置因果层
  第 10–19 层（[9:19]）共享权重循环块，每轮重算 Q/K/V 并复用 RoPE 位置
  第 20–28 层（[19:28]）后置因果层，末位 RMSNorm 后读取 A/B/C/D 行 logits

新增机制：
  - 按路线选择因果 / 全双向 / 渐进式双向掩码，仅作用于中间十层；
  - E4/E5/E7：轮次条件三张零初始化 Embedding(4, D)，编码 step、budget、remaining；
  - E6/E7：Loop-conditioned Attention Head Gating，gate_logits 零初始化，
    门值 2*sigmoid(gate_logits) 初始恒为 1，在 SDPA 输出之后、o_proj 之前按查询头缩放。
"""
from __future__ import annotations

import contextlib
import os
import shutil
import types

import torch
from torch import nn
from torch.nn import functional as F

from inner import Damped
from attention_masks import MODES, bidirectional_for_round, valid_key_mask

# 实验路线定义。single=True 的组只执行 K=1（独立单遍）。
ARM_SPECS = {
    "B0": dict(mode="causal", condition=False, gate=False, single=True),
    "E0": dict(mode="causal", condition=False, gate=False, single=False),
    "E1": dict(mode="full", condition=False, gate=False, single=True),
    "E2": dict(mode="full", condition=False, gate=False, single=False),
    "E3": dict(mode="hybrid", condition=False, gate=False, single=False),
    "E4": dict(mode="causal", condition=True, gate=False, single=False),
    "E5": dict(mode="hybrid", condition=True, gate=False, single=False),
    "E6": dict(mode="causal", condition=False, gate=True, single=False),
    "E7": dict(mode="hybrid", condition=True, gate=True, single=False),
}
ALL_ARMS = tuple(ARM_SPECS)
LOOP_LAYERS = (9, 19)  # 0 起始切片 [9:19]，即第 10–19 层
PREFIX_LAYERS = (0, 9)
SUFFIX_LAYERS = (19, 28)
MAX_BUDGET = 4
GATE_PATHS = ("P0", "P1", "P2", "P3", "P3BF")


@contextlib.contextmanager
def _exact_matmul(device):
    """Disable TF32 only for the local FP32 projection, restoring the caller's policy."""
    with torch.autocast(device_type=device.type, enabled=False):
        if device.type != "cuda" or not torch.backends.cuda.matmul.allow_tf32:
            yield
            return
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


class _ExactLinear(torch.autograd.Function):
    """Autograd runs after the forward precision context has already exited."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        with _exact_matmul(x.device):
            return F.linear(x, weight.float(), None if bias is None else bias.float())

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        with _exact_matmul(x.device):
            gx = grad @ weight.float() if ctx.needs_input_grad[0] else None
            rows = grad.flatten(0, -2)
            gw = rows.T @ x.flatten(0, -2) if ctx.needs_input_grad[1] else None
            gb = rows.sum(0) if ctx.needs_input_grad[2] else None
        return gx, gw, gb


def _scale_heads(x, gate):
    return (x.unflatten(-1, (gate.numel(), -1)) * gate[:, None]).flatten(-2)


def gate_project(x, weight, bias, gate, path):
    """Project [B,L,H*Dh] with one FP32 gate per head. Bias enters exactly once."""
    if path not in GATE_PATHS or gate.ndim != 1 or not gate.numel() or x.shape[-1] % gate.numel():
        raise ValueError(f"Invalid gate projection: {path}, x={x.shape}, gate={gate.shape}")
    if path == "P0":
        return F.linear(_scale_heads(x, gate.to(x)), weight, bias).to(x.dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        if path in ("P1", "P2"):
            scaled = _scale_heads(x.float(), gate.float())
            if path == "P2":
                return _ExactLinear.apply(scaled, weight, bias).to(x.dtype)
        else:
            delta = _scale_heads(x.float(), gate.float() - 1.0)
            if path == "P3BF":
                correction = F.linear(delta.bfloat16(), weight.bfloat16())
            else:
                correction = _ExactLinear.apply(delta, weight, None)
    if path == "P1":
        return F.linear(scaled.to(x.dtype), weight, bias).to(x.dtype)
    base = F.linear(x, weight, bias)
    return (base.float() + correction.float()).to(x.dtype)


def arm_budgets(arm: str) -> list[int]:
    """训练后该路线主评测使用的预算列表：单遍 D=1，循环 D=4。"""
    return [1] if ARM_SPECS[arm]["single"] else [1, 2, 3, 4]


def expected_new_params(arm: str, hidden_size: int, num_heads: int) -> int:
    """该路线新增的可训练参数量（用于参数数目断言与测试）。"""
    spec = ARM_SPECS[arm]
    count = 0
    if spec["condition"]:
        count += 3 * MAX_BUDGET * hidden_size
    if spec["gate"]:
        count += MAX_BUDGET * (LOOP_LAYERS[1] - LOOP_LAYERS[0]) * num_heads
    return count


class AttentionDamped(Damped):
    """在 Damped 的基础上支持注意力路线、轮次条件与注意力头门控。"""

    def __init__(self, lm, arm: str = "E0", gate_path: str = "P0"):
        if arm not in ARM_SPECS:
            raise ValueError(f"未知实验路线 {arm!r}，可选: {ALL_ARMS}")
        if gate_path not in GATE_PATHS or (arm == "B0" and gate_path != "P0"):
            raise ValueError(f"Invalid gate path {gate_path!r} for {arm}")
        super().__init__(lm)
        self.gate_path = gate_path
        spec = ARM_SPECS[arm]
        self.arm = arm
        self.mode = spec["mode"]
        self.use_condition = spec["condition"]
        self.use_gate = spec["gate"]
        self.single = spec["single"]

        cfg = lm.config
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        device = next(lm.parameters()).device

        if self.use_condition:
            # 三张零初始化轮次表：当前轮次、总预算、剩余轮次
            self.step_embed = nn.Embedding(MAX_BUDGET, self.hidden_size).to(device)
            self.budget_embed = nn.Embedding(MAX_BUDGET, self.hidden_size).to(device)
            self.remaining_embed = nn.Embedding(MAX_BUDGET, self.hidden_size).to(device)
            for emb in (self.step_embed, self.budget_embed, self.remaining_embed):
                nn.init.zeros_(emb.weight)

        if self.use_gate:
            middle = LOOP_LAYERS[1] - LOOP_LAYERS[0]
            # 零初始化后 2*sigmoid(0)=1，初始路径与无门控模型一致
            self.gate_logits = nn.Parameter(
                torch.zeros(MAX_BUDGET, middle, self.num_heads, device=device)
            )

        self._active_gate = None
        self._gate_hooks = []
        self._project_gate = self.use_gate or gate_path != "P0"
        if self.use_gate and gate_path == "P0":
            for layer in self._middle_layers():
                hook = layer.self_attn.o_proj.register_forward_pre_hook(self._scale_o_proj_input)
                self._gate_hooks.append(hook)

        # 测试时设为 list 可记录每层每轮实际传入的 mask 与层对象身份
        self.trace = None

    # ------------------------------------------------------------------ 结构工具
    def _middle_layers(self):
        layers = self.base.model.layers
        return [layers[i] for i in range(*LOOP_LAYERS)]

    def _scale_o_proj_input(self, module, args):
        """o_proj 前置钩子：把 [B, L, H*Dh] 恢复为 [B, L, H, Dh] 后按查询头缩放。

        仅在门控路线且当前轮设置过 _active_gate 时生效；初始门值恒为 1。
        缩放发生在 SDPA 输出之后、o_proj 投影之前，不触碰 RoPE 与 GQA。
        """
        gate = getattr(self, "_active_gate", None)
        if gate is None:
            return None
        x = args[0]
        return (_scale_heads(x, gate.to(x)),) + tuple(args[1:])

    @contextlib.contextmanager
    def _projection(self, proj, step, offset):
        # Keep the Linear module, parameters and external hooks intact. Replace only
        # its active call so that P2/P3 do not compute a discarded native projection.
        gate = (self.gate_for(step, offset) if self.use_gate else
                proj.weight.new_ones(self.num_heads, dtype=torch.float32))
        self._active_gate = gate
        previous = proj.__dict__.get("forward")
        try:
            if self.gate_path != "P0":
                def project(input):
                    return gate_project(input, proj.weight, proj.bias, gate, self.gate_path)
                proj.forward = project
            yield
        finally:
            if self.gate_path != "P0":
                if previous is None:
                    proj.__dict__.pop("forward", None)
                else:
                    proj.forward = previous
            self._active_gate = None

    def remove_gate_hooks(self):
        """移除门控钩子，避免测试中复用同一底座时残留钩子。"""
        self._project_gate = False
        for hook in getattr(self, "_gate_hooks", []):
            hook.remove()
        if hasattr(self, "_gate_hooks"):
            self._gate_hooks = []
        self._active_gate = None

    # ------------------------------------------------------------------ 轮次编码
    def condition(self, step: int, total: int) -> torch.Tensor:
        """返回 [1, 1, hidden] 的轮次条件向量（三表之和）。"""
        if not self.use_condition:
            raise RuntimeError(f"{self.arm} 未启用轮次条件")
        if not (1 <= total <= MAX_BUDGET):
            raise ValueError(f"总预算 total 必须在 1..{MAX_BUDGET}，实际 {total}")
        if not (0 <= step < total):
            raise ValueError(f"非法轮次 step={step}, total={total}")
        device = self.step_embed.weight.device
        idx_step = torch.tensor([step], dtype=torch.long, device=device)
        idx_budget = torch.tensor([total - 1], dtype=torch.long, device=device)
        idx_remain = torch.tensor([total - 1 - step], dtype=torch.long, device=device)
        return self.step_embed(idx_step) + self.budget_embed(idx_budget) + self.remaining_embed(idx_remain)

    def gate_for(self, step: int, offset: int) -> torch.Tensor:
        """第 step 轮、中间层偏移 offset 的逐头门控系数，形状 [num_heads]。"""
        if not self.use_gate:
            raise RuntimeError(f"{self.arm} 未启用注意力头门控")
        return 2.0 * torch.sigmoid(self.gate_logits[step, offset])

    # ------------------------------------------------------------------ 循环前向
    def _check_budget(self, k) -> int:
        k = int(k)
        if not (1 <= k <= MAX_BUDGET):
            raise ValueError(f"K 必须在 1..{MAX_BUDGET}，实际 {k}")
        if self.single and k != 1:
            raise ValueError(f"{self.arm} 为独立单遍组，只允许 K=1，收到 K={k}")
        return k

    def loop_step(self, h, pe, pos, ends, step, total, damp=True):
        """执行一轮中间十层，返回更新后的隐藏状态。"""
        total = self._check_budget(total)
        if not (0 <= step < total):
            raise ValueError(f"非法轮次 step={step}, total={total}")

        bidir = bidirectional_for_round(self.mode, step, total)
        mask = valid_key_mask(ends, h.shape[1]) if bidir else None

        # 轮次条件只加在中间块入口；阻尼起点仍是未加条件的 h
        u = h + self.condition(step, total).to(h.dtype) if self.use_condition else h
        q = u
        layers = self.base.model.layers
        for offset, idx in enumerate(range(*LOOP_LAYERS)):
            if self.trace is not None:
                self.trace.append(
                    dict(
                        round=step,
                        layer=idx,
                        bidirectional=bidir,
                        mask=None if mask is None else tuple(mask.shape),
                        mask_dtype=None if mask is None else str(mask.dtype),
                        layer_id=id(layers[idx]),
                    )
                )
            projection = (self._projection(layers[idx].self_attn.o_proj, step, offset)
                          if self._project_gate else contextlib.nullcontext())
            with projection:
                q = layers[idx](
                    q,
                    attention_mask=mask,
                    position_embeddings=pe,
                    position_ids=pos,
                    use_cache=False,
                )

        if total == 1 or not damp:
            return q
        # Euler 阻尼：h_{t+1} = h_t + (F(h_t) - h_t) / K
        return torch.lerp(h.float(), q.float(), 1.0 / total).to(q.dtype)

    def decode(self, h, ends, pe, pos):
        """后缀因果层 + 末位 RMSNorm + A–D 四行 LM Head，输出 FP32 logits。"""
        h = self.segment(h, SUFFIX_LAYERS[0], SUFFIX_LAYERS[1], pe, pos)
        rows = torch.arange(h.shape[0], device=h.device)
        h = self.base.model.norm(h[rows, ends])
        with torch.autocast(device_type=h.device.type, enabled=False):
            return h.float() @ self.base.lm_head.weight[32:36].float().T

    def run_budget(self, u, pe, pos, ends, k, damp=True):
        """从中间块入口 u 出发，独立运行 K 轮后再执行后缀与读出。"""
        k = self._check_budget(k)
        h = u
        for step in range(k):
            h = self.loop_step(h, pe, pos, ends, step, k, damp=damp)
        return self.decode(h, ends, pe, pos)

    @contextlib.contextmanager
    def forced_mode(self, mode: str):
        """临时切换注意力模式（仅用于强制因果旁路与参考路径核对）。"""
        if mode not in MODES:
            raise ValueError(f"未知注意力模式: {mode!r}")
        old = self.mode
        self.mode = mode
        try:
            yield self
        finally:
            self.mode = old


# ---------------------------------------------------------------------- 显式参考路径
def eager_attention_forward_reference(attn, hidden_states, attention_mask, position_embeddings):
    """与 Qwen3Attention 等价的显式 attention 参考实现（float 加法掩码）。"""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    n_rep = attn.num_key_value_groups
    if n_rep > 1:
        b, kh, length, dim = k.shape
        k = k[:, :, None, :, :].expand(b, kh, n_rep, length, dim).reshape(b, kh * n_rep, length, dim)
        b, vh, length, dim = v.shape
        v = v[:, :, None, :, :].expand(b, vh, n_rep, length, dim).reshape(b, vh * n_rep, length, dim)

    scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
    length = q.shape[2]
    if attention_mask is None:
        allow = torch.tril(torch.ones(length, length, dtype=torch.bool, device=q.device))
        mask = allow[None, None]
    else:
        mask = attention_mask.bool()
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, v).transpose(1, 2).contiguous().reshape(*input_shape, -1)
    return attn.o_proj(out)


@contextlib.contextmanager
def reference_attention_context(net):
    """临时把中间十层的 self_attn 替换为显式 eager 参考实现，退出时恢复。"""
    modules = [net.base.model.layers[i].self_attn for i in range(*LOOP_LAYERS)]
    saved = []
    try:
        for attn in modules:
            had_instance = "forward" in attn.__dict__
            old_instance = attn.__dict__.get("forward")

            def make_forward(module):
                def forward(self, hidden_states, attention_mask=None, position_ids=None,
                            past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
                    out = eager_attention_forward_reference(
                        module, hidden_states, attention_mask, position_embeddings
                    )
                    return out, None

                return types.MethodType(forward, module)

            saved.append((attn, had_instance, old_instance))
            attn.forward = make_forward(attn)
        yield
    finally:
        for attn, had_instance, old_instance in saved:
            if had_instance:
                attn.forward = old_instance
            else:
                attn.__dict__.pop("forward", None)


@torch.no_grad()
def reference_bidirectional_logits(net, x, ends, k=1, mode=None):
    """在显式 eager 注意力参考路径下计算 logits（用于核对双向掩码是否真正生效）。"""
    if mode is None:
        mode = net.mode
    with reference_attention_context(net), net.forced_mode(mode):
        return net(x, ends, k)


# ---------------------------------------------------------------------- 设备与数据工具
def select_device(force_cpu: bool = False) -> torch.device:
    """选择运行设备。

    原训练服务器（Linux + NVIDIA + nvidia-smi）沿用 gpu_policy 的物理 GPU 2/6 限制；
    本机 Windows + ROCm 或显式设置 ATTENTION_DEVICE=cpu 时跳过该策略。
    """
    if force_cpu or os.environ.get("ATTENTION_DEVICE", "").lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if os.name != "nt" and shutil.which("nvidia-smi") and getattr(torch.version, "hip", None) is None:
        from gpu_policy import select as select_gpu

        select_gpu()
    return torch.device("cuda")


def load_tokenizer_and_model(model_dir, device: torch.device):
    """按原项目方式加载对话版 Qwen3-0.6B（关闭 thinking 模板由 extract.prompt 处理）。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = str(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lm = (
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    if getattr(lm.config, "vocab_size", 0) >= 36:
        ids = [tok.encode(s, add_special_tokens=False) for s in "ABCD"]
        if ids != [[32], [33], [34], [35]]:
            raise ValueError(f"tokenizer 的 A–D 编码不是 32–35: {ids}")
    return tok, lm


@contextlib.contextmanager
def autocast_ctx(device: torch.device, enabled: bool = True):
    """GPU 上用 BF16 混合精度，CPU 上保持 FP32。"""
    if enabled and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yield
    else:
        yield


@torch.no_grad()
def predict_budgets(net, ds, budgets, device, damp=True):
    """共享前缀依次计算多个独立预算终点，返回 [N, len(budgets), 4] 的前缀共享评测结果。

    仅用于训练期开发集选择与测试；正式评测脚本对每个预算做完整独立前向以测延迟。
    注意：各预算都从同一 h=u 独立运行，不把 K=4 的中间状态当作 K=3 的终点。
    """
    items, y, _ = ds
    z = torch.empty((len(y), len(budgets), 4), device=device, dtype=torch.float32)
    net.eval()
    with autocast_ctx(device):
        for x, end, ix in items:
            pre = net.prefix(x)
            for j, k in enumerate(budgets):
                z[ix, j] = net.run_budget(*pre, end, k, damp).float()
    return z


def make_batches(rows, tok, device: torch.device, limit: int = 9500):
    """按原 core.batches 的排序、分组、右填充与 ends 规则构造批次，可指定设备。"""
    from extract import prepare

    seq = prepare(rows, tok)
    y = torch.tensor([r.get("answer", -1) for r in rows], device=device)
    groups = []
    ids = []
    for i in sorted(range(len(rows)), key=lambda j: len(seq[j][0])):
        if ids and (len(ids) + 1) * len(seq[i][0]) > limit:
            groups.append(ids)
            ids = []
        ids.append(i)
    if ids:
        groups.append(ids)
    items = []
    for ix in groups:
        length = max(len(seq[b][0]) for b in ix)
        x = torch.tensor([seq[b][0] + [0] * (length - len(seq[b][0])) for b in ix], device=device)
        ends = torch.tensor([len(seq[b][0]) - 1 for b in ix], device=device)
        items.append((x, ends, torch.tensor(ix, device=device)))
    return items, y, sum(len(r[0]) for r in seq)
