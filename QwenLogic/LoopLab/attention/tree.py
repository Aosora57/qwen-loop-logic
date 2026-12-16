"""Shared-prompt, branch-causal attention for the 28-layer Qwen3 decoder.

R2A keeps the original prompt and positions. R2B also restarts each option's
RoPE index. R2C additionally uses a neutral prompt, independent tokenization
and identical option delimiters. Candidates have no path to each other, while
the causal assistant suffix can compare the complete set.
"""
import re

import torch

MODES = ("R2A", "R2B", "R2C")
OPTIONS = (0, 1, 2, 3)
INSTRUCTION = "请仔细阅读以下逻辑推理题，从四个选项中选择最符合题意的一项。\n\n"
# Keep content such as "A同学" or a bare letter. Remove an explicit list marker.
MARKER = re.compile(r"^(?:[（(][A-DＡ-Ｄ][)）]|[A-DＡ-Ｄ]\s*[.．、:：)）,，·])\s*", re.I)


def prepare(rows, tok, mode, order=OPTIONS):
    """Return (ids, seven inclusive endpoints) per row, following extract.prepare."""
    if mode not in MODES or sorted(order) != list(OPTIONS):
        raise ValueError("Invalid tree mode or option order")
    if mode != "R2C":
        import extract
        return extract.prepare(rows, tok, order)
    if not rows:
        return []
    lead, tail = tok.apply_chat_template(
        [dict(role="user", content="[REPLACE]")], tokenize=False,
        add_generation_prompt=True, enable_thinking=False).split("[REPLACE]")
    pieces = []
    for row in rows:
        if len(row["options"]) != 4:
            raise ValueError("Expected four options")
        pieces.extend((lead + INSTRUCTION + row["text"].strip(), "\n" + row["question"].strip()))
        # Encode each branch separately. The nonempty delimiter also anchors an empty option.
        for i in order:
            text = MARKER.sub("", row["options"][i].strip(), count=1)
            pieces.append("\n选项：" + text)
        pieces.append(tail)
    tokens = tok(pieces, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
    result = []
    for start in range(0, len(tokens), 7):
        ids, ends = [], []
        for part in tokens[start:start+7]:
            if not part:
                raise ValueError("Empty tree segment after tokenization")
            ids.extend(part)
            ends.append(len(ids) - 1)
        result.append((ids, ends))
    return result


def layout(positions, length, mode):
    """Return Boolean SDPA visibility [B,1,L,L] and logical RoPE indices [B,L]."""
    if mode not in MODES or positions.ndim != 2 or positions.shape[1] != 7:
        raise ValueError("Expected R2A/B/C and [batch,7] inclusive endpoints")
    col = torch.arange(length, device=positions.device).expand(len(positions), -1)
    # 0 = prompt, 1..4 = parallel options, 5 = decision suffix.
    group = (col[..., None] > positions[:, None, 1:6]).sum(-1)
    q, key = group[:, :, None], group[:, None, :]
    visible = (key == 0) | (q == key) | (q == 5)
    visible.tril_()
    visible &= col[:, None, :] <= positions[:, None, -1:]
    logical = col
    if mode != "R2A":
        # The suffix keeps its original absolute offsets. Their starting index
        # depends on total length only, hence is unchanged by a permutation.
        previous_end = positions.gather(1, group)
        reset = positions[:, 1:2] + col - previous_end
        logical = torch.where((group >= 1) & (group <= 4), reset, col)
    return visible[:, None], logical


def forward_hidden(lm, x, positions, k, mode):
    """Return [B,L,D] before final RMSNorm. Share one tree mask across every layer."""
    core = lm.model
    if k not in (1, 2, 3, 4) or len(core.layers) != 28 or len(positions) != len(x):
        raise ValueError("Expected a 28-layer Qwen3, K=1..4 and aligned input rows")
    mask, pos = layout(positions, x.shape[1], mode)
    h = core.embed_tokens(x)
    pe = core.rotary_emb(h, position_ids=pos)

    def segment(state, start, stop):
        for i in range(start, stop):
            state = core.layers[i](state, attention_mask=mask, position_embeddings=pe,
                                   position_ids=pos, use_cache=False)
        return state

    h = segment(h, 0, 9)
    for _ in range(k):
        z = segment(h, 9, 19)
        h = z if k == 1 else torch.lerp(h.float(), z.float(), 1.0 / k).to(z.dtype)
    return segment(h, 19, 28)
