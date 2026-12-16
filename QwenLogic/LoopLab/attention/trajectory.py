"""Frozen dev diagnostics. From LoopLab, run via ../RecurStudy/run_on_card.py:
attention/trajectory.py --run-id trace01 --source-run pilot01 --arm E0 --seed 42
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_audit as ranks
from rank_audit import read, require, report, sha
import attention_eval
import attention_model as model
import attention_train as train
import corpus
import extract
import gpu_policy
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

SOURCES = dict(E0="pilot01", E3="pilot01", E5="gatepilot01", E7="gatepilot01")
PARTS = ("instruction", "stem", "question", "A", "B", "C", "D", "suffix")
SAMPLE = 16
K = 3


def inputs(run, arm, seed):
    require((SOURCES | {"B0": "pilot01"})[arm] == run, "Unexpected source run")
    folder = train.run_dir(run, arm, seed)
    cfg, tr, ev = [read(folder / name) for name in ("config.json", "train.json", "eval_dev.json")]
    path = attention_eval._evaluation_path(cfg, folder)
    spec = model.ARM_SPECS[arm]
    require(cfg["arm_spec"] == spec and cfg["selection_budget"] == tr["selection_k"] == (1 if spec["single"] else K)
            and tr["updates"] == 801 and "new_param_delta" in tr, "Invalid training metadata")
    for obj in (cfg, tr, ev):
        require((obj["run_id"], obj["arm"], obj["seed"]) == (run, arm, seed)
                and obj["params"] == cfg["params"] and not obj.get("smoke")
                and not obj.get("short") and obj.get("gate_path", "P0") == path, "Run mismatch")
    index = report.index_rows("dev")
    hashes = {name: sha(folder / name) for name in
              ("config.json", "train.json", "best.pt", "eval_dev.json", "dev.npz")}
    hashes["eval_index.csv"] = sha(report.INDEX)
    manifest = cfg["data"]["manifest"]
    budgets = model.arm_budgets(arm)
    require(ev["split"] == "dev" and ev["n"] == len(index) == 1562
            and cfg["budgets"] == ev["budgets"] == budgets
            and hashes["best.pt"] == ev["checkpoint_sha256"]
            and manifest["eval_index_sha256"] == hashes["eval_index.csv"] == ev["eval_index_sha256"]
            and ev["validation"] == dict(ids_match=True, gold_match=True, finite=True, budget_order=budgets),
            "Invalid evaluation or checkpoint")
    hashes["model"] = train.model_hashes(train.MODEL_DIR)
    if "gate_path" in cfg:
        require(ev["config_sha256"] == hashes["config.json"] and cfg["model_sha256"] == hashes["model"]
                and all(ev[k] == cfg[k] for k in ("precision", "model_sha256", "source_sha256")),
                "Precision experiment provenance mismatch")
    with np.load(folder / "dev.npz", allow_pickle=False) as archive:
        ids, gold, logits = [archive[k] for k in ("ids", "gold", "logits")]
    report.validate_score_arrays(ids, gold, logits, index, budgets, arm)
    hashes["dev_zh.txt"] = sha(train.DATA_DIR / "dev_zh.txt")
    dev = next(f for f in manifest["files"] if f["file"] == "dev_zh.txt")
    require(dev["actual_sha256"] == dev["expected_sha256"] == hashes["dev_zh.txt"], "Dev hash mismatch")
    keep = set(ids.tolist())
    rows = [r for r in corpus.raw("dev") if str(r["example_id"]) in keep]
    require([str(r["example_id"]) for r in rows] == ids.tolist()
            and [r["answer"] for r in rows] == gold.tolist(), "Dev alignment mismatch")
    groups = np.array([r["stem_group"] for r in index])
    return folder, cfg, rows, hashes, dict(ids=ids, gold=gold, groups=groups), logits


def midpoint(h, block):
    """Two steps of explicit RK2 on f(h)=G(h)-h. Each block input uses model precision."""
    for _ in range(2):
        m = (h.float() + 0.25 * (block(h).float() - h.float())).to(h.dtype)
        h = (h.float() + 0.5 * (block(m).float() - m.float())).to(h.dtype)
    return h


def midpoint_forward(net, x, ends):
    require(net.arm == "E0", "Midpoint requires an autonomous E0 block")
    h, pe, pos = net.prefix(x)
    h = midpoint(h, lambda u: net.loop_step(u, pe, pos, ends, 0, 4, damp=False))
    return net.decode(h, ends, pe, pos)


@torch.no_grad()
def timed(net, batches, device, method):
    forward = (lambda x, end: net(x, end, 4)) if method == "euler" else (
        lambda x, end: midpoint_forward(net, x, end))
    items, y, _ = batches
    out = torch.full((len(y), 4), float("nan"), device=device)
    with model.autocast_ctx(device):
        forward(*items[0][:2])
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for x, end, ix in items:
            out[ix] = forward(x, end)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    return out.cpu().numpy(), dict(seconds=elapsed, ms_per_sample=1000 * elapsed / len(y),
                                    peak_gib=peak, warmup_batches=1, g_calls=4, batches=len(items))


def integration(net, batches, device, arrays, reference):
    scores, result = {}, {}
    for name in ("euler", "midpoint"):
        z, timing = timed(net, batches, device, name)
        if name == "euler":
            require(np.array_equal(z, reference), "Euler K4 does not reproduce dev.npz")
        arrays[name + "_logits"] = z
        scores[name] = ranks.rank_scores(z, arrays["gold"])
        result[name] = dict(timing=timing, metrics=ranks.metrics(scores[name]))
    result["midpoint_minus_euler"] = ranks.paired(
        ranks.stack([scores["euler"]]), ranks.stack([scores["midpoint"]]), arrays["groups"])
    return result


def segments(row, tok):
    text, bounds = extract.prompt(row, tok, range(4))
    start = bounds[0] - len(row["text"].strip())
    tokens = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    # Label by the token's final character. Prefix includes template and instruction.
    ends = np.array(tokens["offset_mapping"])[:, 1]
    part = np.searchsorted([start, *bounds], ends, side="left")
    require(set(part) == set(range(len(PARTS))), "Empty prompt segment")
    return tokens["input_ids"], part


def attention_stats(q, k, scale, parts, bidir):
    """Q/K after RoPE in [heads,length,dim]. FP32 diagnostics, no dropout or padded tokens."""
    n = len(parts)
    onehot = F.one_hot(parts, num_classes=len(PARTS)).float()
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = (q[:, :n].float() @ k[:, :n].float().transpose(-1, -2)) * scale
        if not bidir:
            scores.masked_fill_(torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), -torch.inf)
        probs = scores.softmax(-1)
        entropy = -(probs * probs.clamp_min(1e-38).log()).sum(-1)
        by_part = onehot.T @ probs.mean(0) @ onehot / onehot.sum(0)[:, None]
        return entropy.mean(), by_part


def state_stats(a, b, valid):
    """Per-question norms over all valid token coordinates, excluding right padding."""
    x, y = a.float() * valid, b.float() * valid
    nx, ny = x.flatten(1).norm(dim=1), y.flatten(1).norm(dim=1)
    delta = (y - x).flatten(1).norm(dim=1)
    root = (valid.sum((1, 2)) * a.shape[-1]).sqrt()
    cosine = (x * y).sum((1, 2)) / (nx * ny).clamp_min(1e-30)
    return torch.stack((ny / root, cosine, delta / root, delta / nx.clamp_min(1e-30)), dim=-1)


FIELDS = ("rms", "cosine", "update_rms", "relative_update")


class Capture:
    """Read actual decoder inputs, outputs and normalized Q/K without replacing the SDPA call."""
    def __init__(self, ends, selected):
        self.valid = (torch.arange(int(ends.max()) + 1, device=ends.device)[None] <= ends[:, None])[..., None]
        self.selected = selected
        self.layers = []
        self.attention = []

    def layer(self, module, args, output):
        self.layers.append(state_stats(args[0], output, self.valid))

    def attention_hook(self, module, args, kwargs, output):
        mask = kwargs.get("attention_mask")
        if mask is not None:
            require(mask.dtype == torch.bool and torch.equal(mask[:, 0, 0], self.valid[..., 0]),
                    "Unexpected bidirectional mask")
        require((mask is not None) == self.bidir, "Round mask mismatch")
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_rotary_pos_emb(self.q.transpose(1, 2), self.k.transpose(1, 2), cos, sin)
        k = repeat_kv(k, module.num_key_value_groups)
        self.attention.append([attention_stats(q[i], k[i], module.scaling, parts, self.bidir)
                               for i, parts in self.selected])

    def register(self, stack, net):
        for layer in net._middle_layers():
            stack.callback(layer.register_forward_hook(self.layer).remove)
            if self.selected:
                attn = layer.self_attn
                for key, norm in (("q", attn.q_norm), ("k", attn.k_norm)):
                    handle = norm.register_forward_hook(lambda m, a, y, key=key: setattr(self, key, y))
                    stack.callback(handle.remove)
                stack.callback(attn.register_forward_hook(self.attention_hook, with_kwargs=True).remove)


@torch.no_grad()
def trace(net, batches, device, samples, arrays, reference):
    items, y, _ = batches
    n = len(y)
    arrays.update(logits=np.full((n, K + 1, 4), np.nan, np.float32),
                  state=np.full((n, K, 4), np.nan, np.float32),
                  layers=np.full((n, K, 10, 4), np.nan, np.float32),
                  entry_rms=np.full(n, np.nan, np.float32),
                  sample_indices=np.arange(len(samples)),
                  entropy=np.full((len(samples), K, 10), np.nan, np.float32),
                  interaction=np.full((len(samples), K, 10, len(PARTS), len(PARTS)), np.nan, np.float32))
    masks = [model.bidirectional_for_round(net.mode, t, K) for t in range(K)]
    arrays["bidir"] = np.array(masks)
    for x, ends, ix in items:
        indices = ix.cpu().numpy()
        selected = []
        for i, j in enumerate(indices):
            if j < len(samples):
                ids, parts = samples[j]
                require(len(ids) == int(ends[i]) + 1 and x[i, :len(ids)].tolist() == ids,
                        "Sample tokenization mismatch")
                selected.append((i, torch.as_tensor(parts, device=device, dtype=torch.long)))
        cap = Capture(ends, selected)
        with model.autocast_ctx(device):
            h, pe, pos = net.prefix(x)
            arrays["entry_rms"][indices] = state_stats(h, h, cap.valid)[:, 0].cpu().numpy()
            logits = [net.decode(h, ends, pe, pos)]
            updates = []
            with ExitStack() as stack:
                cap.register(stack, net)
                for step, cap.bidir in enumerate(masks):
                    prev = h
                    h = net.loop_step(prev, pe, pos, ends, step, K)
                    updates.append(state_stats(prev, h, cap.valid))
                    logits.append(net.decode(h, ends, pe, pos))
            require(torch.equal(logits[-1], net.decode(h, ends, pe, pos)), "Repeated suffix changed logits")
        z = torch.stack(logits, dim=1).cpu().numpy()
        require(np.array_equal(z[:, -1], reference[indices]), "K3 endpoint differs from archived dev.npz")
        arrays["logits"][indices] = z
        arrays["state"][indices] = torch.stack(updates, 1).cpu().numpy()
        arrays["layers"][indices] = torch.stack(cap.layers, 1).reshape(len(ix), K, 10, 4).cpu().numpy()
        for b, (i, _) in enumerate(selected):
            arrays["entropy"][indices[i]] = torch.stack([a[b][0] for a in cap.attention]).reshape(K, 10).cpu().numpy()
            arrays["interaction"][indices[i]] = torch.stack([a[b][1] for a in cap.attention]).reshape(
                K, 10, len(PARTS), len(PARTS)).cpu().numpy()
    for key, values in arrays.items():
        if values.dtype.kind == "f":
            require(np.isfinite(values).all(), f"Incomplete output: {key}")


def summarize(arrays):
    z, y = arrays["logits"], arrays["gold"]
    scores = [ranks.rank_scores(z[:, i], y) for i in range(K + 1)]
    arrays.update({key: values.T for key, values in ranks.stack(scores).items()})
    arrays["probabilities"] = report._softmax(z)
    changes = {f"{i}->{j}": ranks.transitions(scores[i], scores[j])
               for i, j in ((0, 1), (1, 2), (2, 3), (1, 3), (0, 3))}
    return dict(metrics=[ranks.metrics(s) for s in scores], changes=changes,
                entry_rms=float(arrays["entry_rms"].mean()), fields=FIELDS,
                states=arrays["state"].mean(0).tolist(), layers=arrays["layers"].mean(0).tolist(),
                masks=["B" if b else "C" for b in arrays["bidir"]],
                attention=dict(parts=PARTS, sample_ids=arrays["ids"][arrays["sample_indices"]].tolist(),
                               sampling="first dev rows in eval_index.csv", n=len(arrays["entropy"]),
                               entropy_nats=arrays["entropy"].mean(0).tolist(),
                               interaction=arrays["interaction"].mean(0).tolist()),
                exact_k3_replay=True, exact_repeated_suffix=True)


def markdown(meta):
    info = meta["trajectory"]
    att = info["attention"]
    lines = [f"# {meta['source_run']} · {meta['arm']} · s{meta['seed']} · dev",
             "", f"固定 K=3，共 {meta['n']} 题，掩码依次为 {' / '.join(info['masks'])}。"
             "第 0 行为共享块入口，各行均用同一后置层和读出头。中间读出不能当作独立预算的结果。"
             "终点重复读出及归档 dev.npz 均逐值一致。未训练，未增加参数。",
             "", "|轮次|准确率 %|NLL|Brier|正确项平均排名|正确项平均概率|RMS|相邻余弦|更新 RMS|相对更新|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, m in enumerate(info["metrics"]):
        state = info["states"][i-1] if i else [info["entry_rms"]]
        lines.append(f"|{i}|{100*m['top1']:.3f}|{m['nll']:.5f}|{m['brier']:.5f}|{m['mean_rank']:.4f}|"
                     f"{m['gold_p']:.5f}|" + "".join(f"{v:.6f}|" for v in state) + ("—|—|—|" if not i else ""))
    lines += ["", "先在每题有效 token 和隐维上整体计算范数与余弦，再等权平均。相对更新分母为前态范数。"
              "错误强化指仍选同一错误项且该项概率上升。", "",
              "|轮次|改对|改错|换答|同错强化|正确项排名上升|正确项概率上升|",
              "|---|---|---|---|---|---|---|"]
    for pair, d in info["changes"].items():
        lines.append(f"|{pair}|{d['fixed']}|{d['spoiled']}|{d['changed']}|{d['same_wrong_stronger']}|"
                     f"{d['rank_better']}|{d['gold_p_up']}|")
    lines += ["", "## 循环层残差与注意力", "",
              f"残差为整个解码层输出减输入，统计覆盖全部题目。熵和注意力质量仅取开发集索引前 {att['n']} 题。"
              "使用真实 Q/K 归一化输出和 RoPE 重建分数，C 为下三角，B 为所有有效键，排除填充。"
              "熵单位为 nat，每题平均所有头和有效查询后按题平均。分段按 token 末字符归属，选项含字母前缀。"
              "箭头表示查询读取键，四个选项作查询时等权平均。注意力质量不能单独证明因果依赖。",
              "", "|轮次|层号（从 0 起）|残差 RMS|相对残差|熵|题干→问题|问题→题干|选项→题干|选项→问题|选项→其他选项|",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for t, layers in enumerate(info["layers"]):
        for j, layer in enumerate(layers):
            a = np.array(att["interaction"][t][j])
            opts = a[3:7, 3:7]
            vals = [layer[2], layer[3], att["entropy_nats"][t][j], a[1, 2], a[2, 1],
                    a[3:7, 1].mean(), a[3:7, 2].mean(), (opts.sum()-opts.trace())/4]
            lines.append(f"|{t+1}|{j+9}|" + "".join(f"{v:.5f}|" for v in vals))
    if "integration" in meta:
        comp = meta["integration"]
        lines += ["", "## E0 等调用次数比较", "",
                  "Euler 四步与显式中点法两步均调用共享块四次，前后各九层只运行一次。"
                  "每种方法以首批预热一次，整套 dev 同步计时一次，包含前后层，不含分词和指标统计。"
                  "中点法按 FP32 计算差值与更新，进入共享块或后置层前还原激活精度。",
                  "", "|方法|准确率 %|NLL|Brier|毫秒/题|峰值分配 GiB|", "|---|---|---|---|---|---|"]
        for name in ("euler", "midpoint"):
            m, tm = comp[name]["metrics"], comp[name]["timing"]
            lines.append(f"|{name}|{100*m['top1']:.4f}|{m['nll']:.6f}|{m['brier']:.6f}|"
                         f"{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|")
        d = comp["midpoint_minus_euler"]
        b = d["bootstrap"]
        lines += ["", f"中点法减 Euler 为 {b['pp']:+.4f} 个百分点，按题干分组配对重采样 10,000 次"
                  f"（种子 62194）的 95% 区间为 {b['ci95']}。改对 {d['fixed']} 题，改错 {d['spoiled']} 题，"
                  f"换答 {d['changed']} 题，同错强化 {d['same_wrong_stronger']} 题。区间未覆盖训练随机性。"]
    lines += ["", "逐题数组见 trajectory.npz。logits、probabilities、rank 的第二轴分别对应入口和第 1–3 轮。"
              "state 和 layers 从第 1 轮起，末轴依次为 RMS、余弦、更新 RMS 和相对更新。"
              "entropy 与 interaction 首轴按 sample_indices 索引，片段顺序与逐层均值见 summary.json。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-run", required=True, choices=sorted(set(SOURCES.values())))
    parser.add_argument("--arm", required=True, choices=SOURCES)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", a.run_id)
            and a.run_id not in {*SOURCES.values(), "reference"} and a.seed >= 0, "Unsafe run ID or seed")
    require(getattr(gpu_policy.select, "active", False), "Launch via RecurStudy/run_on_card.py")
    out = train.run_dir(a.run_id, a.arm, a.seed)
    require(not any(p.is_symlink() for p in (out, out.parent, out.parent.parent)), "Output symlink")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    device = model.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one GPU")
    folder, cfg, rows, hashes, arrays, archived = inputs(a.source_run, a.arm, a.seed)
    tok, lm = model.load_tokenizer_and_model(train.MODEL_DIR, device)
    net = model.AttentionDamped(lm, a.arm, cfg.get("gate_path", "P0")).to(device)
    net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True), strict=True)
    require(sum(p.numel() for p in net.parameters() if p.requires_grad) == cfg["params"]
            and train._new_param_names(net) == cfg["new_param_names"], "Architecture mismatch")
    net.eval().requires_grad_(False)
    batches = model.make_batches(rows, tok, device)
    require(np.array_equal(batches[1].cpu().numpy(), arrays["gold"]), "Batch label mismatch")
    meta = dict(**vars(a), split="dev", n=len(rows), params=cfg["params"], gate_path=net.gate_path,
                sha256=hashes, environment=train.env_info(device, train.MODEL_DIR),
                code={**train.source_hashes(), "trajectory.py": sha(Path(__file__)), "rank_audit.py": sha(Path(ranks.__file__))},
                added_parameters=0, training_updates=0)
    if a.arm == "E0":
        meta["integration"] = integration(net, batches, device, arrays, archived[:, 3])
        print("Midpoint minus Euler", meta["integration"]["midpoint_minus_euler"], flush=True)
    samples = [segments(row, tok) for row in rows[:SAMPLE]]
    trace(net, batches, device, samples, arrays, archived[:, 2])
    net.remove_gate_hooks()
    meta["trajectory"] = summarize(arrays)
    with (out / "trajectory.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    ranks.write(out / "summary.json", meta)
    with (out / "report.md").open("x", encoding="utf8") as file:
        file.write(markdown(meta))
    print(out, flush=True)


if __name__ == "__main__":
    main()
