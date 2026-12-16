"""Frozen decision B0, 6 preregistered block windows × 2 updates, dev only.

From LoopLab: ../../.venv/bin/python ../RecurStudy/run_on_card.py 2 \
attention/frozen_sweep.py --source-run decision01 --seed 42 --run-id frozen01
"""
import argparse
from itertools import combinations
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_report as audit
import rank_audit as ranks
from rank_audit import require, report, sha
from attention import decision_train as dt
import corpus
import gpu_policy

WINDOWS = {4: (6, 12, 18), 10: (3, 9, 15)}
STRATEGIES = {"euler": 0.0, "heavy_ball": 0.5}
POSITIONS = ("early", "middle", "late")


def plan():
    for width, starts in WINDOWS.items():
        for position, start in zip(POSITIONS, starts, strict=True):
            for method, beta in STRATEGIES.items():
                name = f"w{width}_{position}_{method}"
                yield name, dict(width=width, start=start, end=start+width-1, position=position,
                                 method=method, alpha=0.5, beta=beta, calls=2)


def iterate(x, block, beta):
    """Two evaluations of the entire block. Previous state starts at the window input."""
    old = x
    for _ in range(2):
        z = block(x)
        nxt = torch.lerp(x.float(), z.float(), 0.5)
        if beta:
            nxt = nxt + beta * (x.float() - old.float())
        old, x = x, nxt.to(x.dtype)
    return x


class Frozen(dt.Decision):
    """Share exactly the B0 parameters. At K1 use the decision_train forward unmodified."""
    window = None

    def forward(self, x, positions, k=1):
        if k == 1:
            return super().forward(x, positions, 1)
        require(k == 2 and self.arm == "B0" and self.window is not None, "Expected B0 K2 window")
        start, stop = self.window["start"], self.window["end"] + 1
        core = self.base.model
        require(0 <= start < stop <= len(core.layers) == 28, "Invalid Qwen3 window")
        h = core.embed_tokens(x)
        pos = torch.arange(x.shape[1], device=x.device)[None]
        pe = core.rotary_emb(h, position_ids=pos)
        h = self.segment(h, 0, start, pe, pos)
        h = iterate(h, lambda u: self.segment(u, start, stop, pe, pos), self.window["beta"])
        h = self.segment(h, stop, 28, pe, pos)
        last = core.norm(h[torch.arange(len(h), device=h.device), positions[:, -1]])
        with torch.autocast(device_type=h.device.type, enabled=False):
            return last.float() @ self.base.lm_head.weight[32:36].float().T


def source(run, seed):
    """Validate archived training, selection, file hashes, dev evaluation and question order."""
    folder = dt.tr.run_dir(run, "B0", seed)
    rows = report.index_rows("dev")
    require(len(rows) == 1562, "Incomplete dev index")
    facts = dict(model=dt.tr.model_hashes(dt.tr.MODEL_DIR), manifest=audit.manifest(sha(report.INDEX)))
    _, resource = audit.load(folder, "B0", seed, run, rows, facts, {})
    cfg = ranks.read(folder / "config.json")
    require(cfg["deterministic"] and cfg["precision"]["matmul_tf32"] is False,
            "Expected deterministic B0 and TF32 disabled")
    digest = next(f["expected_sha256"] for f in facts["manifest"]["files"] if f["file"] == "dev_zh.txt")
    require(sha(dt.tr.DATA_DIR / "dev_zh.txt") == digest, "Dev file checksum mismatch")
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        ids, gold, original = data["ids"], data["gold"], data["logits"][:, 0]
    keep = set(ids.tolist())
    dev = [r for r in corpus.raw("dev") if str(r["example_id"]) in keep]
    dt.check_dev(dev)
    arrays = dict(ids=ids, gold=gold, groups=np.array([r["stem_group"] for r in rows]))
    return folder, cfg, resource, dev, arrays, original


@torch.no_grad()
def sweep(net, ds, arrays, original):
    items, y, tokens = ds
    require(np.array_equal(y.cpu().numpy(), arrays["gold"]), "Batch gold mismatch")
    padded = sum(x.numel() for x, _, _ in items)
    variants = {"B0": dict(width=0, method="single", calls=1), **dict(plan())}
    outputs, results = [], {}
    for name, spec in variants.items():
        net.window = spec if name != "B0" else None
        scores, timing = dt.predict(net, ds, spec["calls"], timed=True)
        z = scores.cpu().numpy()
        del scores
        if name == "B0":
            require(np.array_equal(z, original), "B0 K1 disagrees with archived dev.npz")
        depth = 28 + spec["width"]
        metrics = ranks.metrics(ranks.rank_scores(z, arrays["gold"]))
        results[name] = dict(**spec, depth=depth, layer_tokens=padded*depth, valid_layer_tokens=tokens*depth,
                             timing=timing, metrics=metrics)
        outputs.append(z)
        print(name, f"accuracy={100*metrics['top1']:.4f}%", timing, flush=True)
    arrays.update(names=np.array(list(variants)), logits=np.stack(outputs))
    return results


def contrasts():
    for name, spec in plan():
        yield "vs_B0", name, "B0"
        if spec["method"] == "heavy_ball":
            yield "momentum", name, name.replace("heavy_ball", "euler")
    for method in STRATEGIES:
        for width in WINDOWS:
            for before, after in combinations(POSITIONS, 2):
                yield "position", f"w{width}_{after}_{method}", f"w{width}_{before}_{method}"
        for pos in POSITIONS:
            yield "width", f"w10_{pos}_{method}", f"w4_{pos}_{method}"


def compare(arrays):
    scores = {str(name): ranks.stack([ranks.rank_scores(z, arrays["gold"])])
              for name, z in zip(arrays["names"], arrays["logits"], strict=True)}
    return [dict(kind=kind, a=a, b=b, **ranks.paired(scores[b], scores[a], arrays["groups"]))
            for kind, a, b in contrasts()]


def render(meta):
    lines = [f"# 冻结 B0 的循环窗口实验 · {meta['source_run']} · seed {meta['seed']}",
             "", f"开发集共 {meta['n']} 题，按题干分为 {meta['stems']} 组。"
             "复用了单遍 B0 的权重与因果掩码，未增加参数或训练更新。K1 分数已逐值匹配源文件。",
             "", "[Training-Free Looped Transformers](https://arxiv.org/pdf/2605.23872) "
             "表中采用 F(x)=G(x)−x，附录 A 按零起始闭区间编号。附录 E 的 Qwen3-0.6B-Base "
             "结果使用逐层迭代、末轮缓存和多任务宏平均。本实验使用微调后的决策模型，"
             "对连续整块 G 做两次迭代，完整前向分类，不使用 KV 缓存。"
             "采用 x′=x+0.5F(x)+β(x−x_old)，初始 x_old=x，Euler 取 β=0，Heavy-ball 取 β=0.5。"
             "按 FP32 更新后转回 BF16。预设六个窗口各测两种方法，全部列出。",
             "", "每项用首批预热一次，按原评测流程同步计时一次，峰值为 PyTorch 分配显存。"
             "层 token 按含右填充的输入长度乘实际层数统计。计时与实验顺序可能有关。",
             "", "|方案|闭区间|层数|层 token|准确率 %|NLL|Brier|毫秒/题|峰值 GiB|",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, result in meta["results"].items():
        interval = "—" if name == "B0" else f"[{result['start']}, {result['end']}]"
        m, tm = result["metrics"], result["timing"]
        lines.append(f"|{name}|{interval}|{result['depth']}|{result['layer_tokens']}|{100*m['top1']:.4f}|"
                     f"{m['nll']:.6f}|{m['brier']:.6f}|{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|")
    lines += ["", "配对差为前者减后者。按题干分组重采样 10,000 次，种子 62194，"
              "报告逐项 95% 区间，未校正多重比较，不涵盖训练随机性。位置比较固定长度，"
              "长度比较固定中心并多执行六层。换答包括两次都错但答案不同的题目。"]
    for kind, title in (("vs_B0", "对单遍基线"), ("momentum", "同窗口动量效应"),
                        ("position", "同长度位置效应"), ("width", "同中心长度效应")):
        lines += ["", f"## {title}", "", "|前者|后者|准确率差 pp|95% 区间|改对|改错|换答|换答 %|ΔNLL|ΔBrier|",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for c in meta["comparisons"]:
            if c["kind"] == kind:
                b = c["bootstrap"]
                lines.append(f"|{c['a']}|{c['b']}|{b['pp']:+.4f}|{b['ci95']}|{c['fixed']}|{c['spoiled']}|"
                             f"{c['changed']}|{b['answer_change_rate']:.4f}|{c['delta_nll']:+.6f}|{c['delta_brier']:+.6f}|")
    lines += ["", "scores.npz 的 logits 轴依次为方案 names、题号 ids、选项 A–D。标签 gold 从 0 起。"]
    return "\n".join(lines) + "\n"


def output_folder(run, source_run, seed):
    for name in (run, source_run):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name) and name != "reference",
                "Invalid run ID")
    require(run != source_run and 0 <= seed < 2**32, "Expected a new run and a valid seed")
    path = dt.tr.run_dir(run, "B0", seed)
    require(not any(p.is_symlink() for p in (path, path.parent, path.parent.parent)), "Output symlink")
    path.mkdir(parents=True, exist_ok=False)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", default="decision01")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    require(getattr(gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py")
    out = output_folder(args.run_id, args.source_run, args.seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = dt.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected a single CUDA GPU")
    folder, cfg, resource, dev, arrays, original = source(args.source_run, args.seed)
    precision = dt.tr.precision_info(device, "P0")
    precision.update(deterministic=torch.are_deterministic_algorithms_enabled(), readout="float32",
                     cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    env = dt.tr.env_info(device, dt.tr.MODEL_DIR)
    require(precision == cfg["precision"] and report._environment(env) == report._environment(cfg["environment"]),
            "B0 precision or runtime mismatch")
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    ds = dt.make_batches(dev, tok, device)
    net = dt.reload_model(Frozen(lm, "B0").to(device), folder / "best.pt").requires_grad_(False)
    require(sum(p.numel() for p in net.parameters()) == cfg["params"], "Parameter count mismatch")
    results = sweep(net, ds, arrays, original)
    meta = dict(**vars(args), arm="B0", split="dev", n=len(dev), stems=len(np.unique(arrays["groups"])),
                source=resource, precision=precision, environment=env, params=cfg["params"],
                same_eval_gpu=env["visible_devices_env"] == resource["eval_gpu"],
                source_model_sha256=cfg["model_sha256"], index_sha256=sha(report.INDEX),
                code_sha256={p.name: sha(p) for p in (Path(__file__), Path(audit.__file__), Path(ranks.__file__))},
                training_updates=0, new_params=0, exact_k1_replay=True, warmup_batches=1,
                mode="block", cache=False, results=results, comparisons=compare(arrays))
    with (out / "scores.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    ranks.write(out / "summary.json", meta)
    with (out / "report.md").open("x", encoding="utf8") as file:
        file.write(render(meta))
    print(out, flush=True)


if __name__ == "__main__":
    main()
