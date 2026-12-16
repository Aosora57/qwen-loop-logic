"""Precision/backend diagnostic on frozen neutral-tree checkpoints. No accuracy selection."""
import argparse
from functools import partial
import os
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import permutation as perm
from rank_audit import read, require, sha, write

CONTROL_SEED = 62194


def describe(logits):
    """Score spans use original content. Break exact ties in displayed order."""
    require(logits.ndim == 3 and logits.shape[1:] == (4, 4) and np.isfinite(logits).all(), "Invalid scores")
    content = np.take_along_axis(logits, perm.ORDERS.argsort(1)[None], axis=2)
    answers = perm.ORDERS[np.arange(4), logits.argmax(2)]
    tied = (logits == logits.max(2, keepdims=True)).sum(2) > 1
    centered = content.astype(np.float64) - content.mean(2, keepdims=True, dtype=np.float64)
    return dict(content=content, answers=answers, tied=tied,
                flip=(answers != answers[:, :1]).any(1),
                span=np.ptp(content, axis=1).max(1), centered_span=np.ptp(centered, axis=1).max(1),
                max_abs_vs_abcd=np.abs(content - content[:, :1]).max((1, 2)))


def selection(keep, flips):
    cases = np.flatnonzero(keep & flips)
    controls = np.flatnonzero(keep & ~flips)
    require(0 < len(cases) <= len(controls), "Need flips and at least as many eligible controls")
    pick = np.random.default_rng(CONTROL_SEED).choice(controls, size=len(cases), replace=False)
    return np.sort(np.concatenate([cases, pick]))


def validate_archive(args, rows, source_hashes, arrays, ref, k):
    folder = perm.ROOT / args.perm_run / args.arm / f"s{args.seed}"
    meta = read(folder / "summary.json")
    expect = dict(source_run=args.source_run, run_id=args.perm_run, arm=args.arm, seed=args.seed,
                  orders=perm.NAMES, split="dev", original_exact=True, k=k, n_all=len(rows),
                  source_sha256=source_hashes, script_sha256=sha(Path(perm.__file__)),
                  scores_sha256=sha(folder / "dev.npz"))
    require(all(meta.get(name) == value for name, value in expect.items()), "Permutation provenance mismatch")
    excluded = perm.exclusions(rows)
    require(read(folder / "excluded.json") == excluded and len(excluded) == meta["excluded"], "Exclusions changed")
    keep = np.array([str(r["example_id"]) not in excluded for r in rows])
    with np.load(folder / "dev.npz", allow_pickle=False) as archive:
        scores = archive["position_logits"]
        require(np.array_equal(scores[:, 0], ref), "ABCD differs from source")
        metrics, derived = perm.analyze(scores, arrays["gold"], keep)
        require(metrics == meta["metrics"], "Permutation metrics mismatch")
        for key, value in {**arrays, **derived}.items():
            require(np.array_equal(archive[key], value), f"Permutation mismatch: {key}")
    return scores, keep, {name: sha(folder / name) for name in ("summary.json", "excluded.json", "dev.npz")}


def math_replay(net, items, k, indices, bf16):
    """Keep the original batch and padded width for each selected item, including its neighbours."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    device = items[0][0].device
    selected = set(indices.tolist())
    batches = [batch for batch in items if selected.intersection(batch[2].tolist())]
    result = torch.full((sum(len(ix) for _, _, ix in items), 4, 4), torch.nan, device=device)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=bf16):
        for i, order in enumerate(perm.ORDERS):
            for x, pos, ix in (perm.rotate_neutral(batches, order) if i else batches):
                result[ix, i] = net(x, pos, k).float()
    return result[torch.as_tensor(indices, device=device)].cpu().numpy()


def summarize(paths, cases):
    summary = {}
    for group, mask in (("flipped", cases), ("control", ~cases)):
        stats = summary[group] = {}
        for name, values in paths.items():
            z = values["content"][mask]
            stats[name] = dict(n=len(z), flips=int(values["flip"][mask].sum()),
                               tied_items=int(values["tied"][mask].any(1).sum()),
                               tied_max_count=int(values["tied"][mask].sum()),
                               mean_span=float(values["span"][mask].mean()),
                               max_span=float(values["span"][mask].max()),
                               max_centered_span=float(values["centered_span"][mask].max()),
                               max_abs_vs_abcd=float(values["max_abs_vs_abcd"][mask].max()),
                               max_abs_vs_bf16=float(np.abs(z - paths["bf16_native"]["content"][mask]).max()),
                               max_abs_vs_bf16_math=float(np.abs(z - paths["bf16_math"]["content"][mask]).max()))
    return summary


def markdown(summary):
    lines = [f"# {summary['arm']} K{summary['k']} 四序精度回放", "",
             f"从 {summary['eligible']} 道合格题中取全部原始翻转题，另用固定随机种子 {CONTROL_SEED} 抽取等量未翻转题。"
             "四序 BF16 默认后端已逐值复现。分数先映射回选项内容，平分时按显示顺序取第一个。", "",
             "| 子集 | 路径 | 题数 | 翻转题 | 最高分并列题 | 平均跨度 | 最大跨度 | 最大中心化跨度 | 与默认 BF16 最大绝对差 | 与数学 BF16 最大绝对差 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("flipped", "原翻转"), ("control", "对照")):
        for name, d in summary["metrics"][key].items():
            lines.append(f"| {label} | {name} | {d['n']} | {d['flips']} | {d['tied_items']} | "
                         f"{d['mean_span']:.7g} | {d['max_span']:.7g} | {d['max_centered_span']:.7g} | "
                         f"{d['max_abs_vs_bf16']:.7g} | {d['max_abs_vs_bf16_math']:.7g} |")
    lines.extend(["", "跨度为同一内容四序最大分数减最小分数，逐题取四项最大值。中心化先减去各序四项均值。",
                  "", summary["limitations"]])
    return "\n".join(lines) + "\n"


def run(args):
    names = (args.source_run, args.perm_run, args.run_id)
    require(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", n) for n in names)
            and len(set(names)) == 3 and args.seed >= 0 and args.run_id not in
            ("reference", "pilot01", "gatepilot01"), "Invalid run")
    out = perm.ROOT / args.run_id / args.arm / f"s{args.seed}"
    require(out.resolve() == out and not out.exists(), "Refusing to overwrite diagnostic")
    cfg = read(perm.ROOT / args.source_run / args.arm / f"s{args.seed}" / "config.json")
    if cfg["deterministic"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from attention import decision, decision_train as dt
    import gpu_policy
    require(getattr(gpu_policy.select, "active", False), "Launch via run_on_card.py")
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = dt.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA GPU")
    folder, cfg, rows, hashes, arrays, z = perm.decision_inputs(args.source_run, args.arm, args.seed, device)
    k = cfg["selection_budget"]
    ref = z[:, cfg["budgets"].index(k)]
    archived, keep, perm_hashes = validate_archive(args, rows, hashes, arrays, ref, k)
    flips = describe(archived)["flip"]
    idx = selection(keep, flips)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = dt.reload_model(decision.Decision(lm, args.arm).to(device), folder / "best.pt").requires_grad_(False)
    require(net.base.model.embed_tokens.weight.dtype == torch.bfloat16 and
            lm.config._attn_implementation == "sdpa", "Expected BF16 SDPA")
    batcher = partial(decision.make_batches, tree_mode="R2C")
    native = perm.replay(net, rows, tok, device, k, ref, batcher, neutral=True)
    require(np.array_equal(native, archived), "BF16 four-order replay differs from archive")
    batches = batcher(rows, tok, device)[0]
    paths = {"bf16_native": describe(native[idx])}
    paths["bf16_math"] = describe(math_replay(net, batches, k, idx, True))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net.float()
    net.check_tied()
    require(all(p.dtype == torch.float32 for p in net.parameters()), "FP32 conversion failed")
    paths["fp32_math"] = describe(math_replay(net, batches, k, idx, False))
    ids = arrays["ids"][idx]
    summary = dict(**vars(args), split="dev", k=k, orders=perm.NAMES, control_seed=CONTROL_SEED,
                   eligible=int(keep.sum()), selected_ids=ids.tolist(), original_flip=flips[idx].tolist(),
                   source_sha256=hashes, permutation_sha256=perm_hashes, script_sha256=sha(Path(__file__)),
                   bf16_all_orders_exact=True, metrics=summarize(paths, flips[idx]),
                   environment=dt.tr.env_info(device, dt.tr.MODEL_DIR), source_precision=cfg["precision"],
                   fp32=dict(autocast=False, tf32=False, sdpa="math", storage="upcast_bf16_backbone"),
                   limitations="默认 BF16 与数学 BF16 之差反映后端及其内部累积方式；数学 BF16 与数学 FP32 "
                               "比较固定后端下的计算精度。FP32 禁用 TF32 和 autocast，由已存储的 BF16 主干转成 FP32，"
                               "无法恢复训练期未保存的主权重精度。样本按翻转筛选，不能推断整体准确率或唯一因果来源。")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "scores.npz").open("xb") as fp:
        np.savez_compressed(fp, ids=ids, indices=idx, original_flip=flips[idx], orders=perm.ORDERS,
                            **{f"{name}_{key}": v for name, d in paths.items() for key, v in d.items()})
    summary["scores_sha256"] = sha(out / "scores.npz")
    write(out / "summary.json", summary)
    (out / "report.md").write_text(markdown(summary), encoding="utf8")
    print(markdown(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-run", "perm-run", "run-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--arm", required=True, choices=["R2C", "R2D"])
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
