"""纯 PyTorch 的注意力掩码与循环轮次调度工具。

约定：
- 布尔掩码中 True 表示“允许读取”，与 PyTorch SDPA 的 attn_mask 语义一致。
- 右填充序列中 ends[b] 是最后一个有效 token 的下标（含该位置）。
- 因果分支不在外部构造掩码，沿用逐层 attention_mask=None，由 Qwen3/SDPA 的
  is_causal 默认行为约束；valid_key_mask 只用于双向分支，形状 [B, 1, 1, L]，
  仅屏蔽无效 Key，不展开成 [B, H, L, L]，避免显存浪费。
"""
from __future__ import annotations

import torch

MODES = ("causal", "full", "hybrid")


def valid_key_mask(ends: torch.Tensor, length: int) -> torch.Tensor:
    """构造仅屏蔽右填充 Key 的布尔掩码，形状 [B, 1, 1, L]。

    ends[b] 为最后有效位置下标，因此 valid 条件为 key_pos <= ends[b]。
    每个 Query 行至少能看到 ends[b] 位置的 Key，不会出现整行不可见。
    """
    if ends.ndim != 1:
        raise ValueError(f"ends 必须是一维张量，实际形状 {tuple(ends.shape)}")
    if length < 1:
        raise ValueError("length 必须为正整数")
    positions = torch.arange(length, device=ends.device)
    allow = positions[None, :] <= ends[:, None]  # [B, L]
    return allow[:, None, None, :]  # [B, 1, 1, L]


def causal_mask(length: int, device=None) -> torch.Tensor:
    """返回标准下三角布尔因果掩码 [1, 1, L, L]，供测试与参考实现使用。"""
    if length < 1:
        raise ValueError("length 必须为正整数")
    positions = torch.arange(length, device=device)
    allow = positions[:, None] >= positions[None, :]
    return allow[None, None, :, :]


def bidirectional_for_round(mode: str, step: int, total: int) -> bool:
    """返回第 step 轮（从 0 开始）在给定总预算 total 下是否启用双向注意力。"""
    if mode not in MODES:
        raise ValueError(f"未知注意力模式: {mode!r}")
    if total < 1 or not (0 <= step < total):
        raise ValueError(f"非法轮次 step={step}, total={total}")
    if mode == "causal":
        return False
    if mode == "full":
        return True
    # hybrid：首轮保持因果，后续轮次开放有效输入内的双向全注意力
    return step > 0


def round_mask(mode: str, step: int, total: int, ends: torch.Tensor, length: int):
    """返回该轮应传给 decoder layer 的 attention_mask；因果轮返回 None。"""
    if not bidirectional_for_round(mode, step, total):
        return None
    return valid_key_mask(ends, length)
