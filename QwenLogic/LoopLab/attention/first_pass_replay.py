"""T3 dev-only first-pass replay. CPU example from LoopLab:
../../.venv/bin/python attention/first_pass_replay.py --cpu --smoke --limit 8 \
    --threads 16 --cpu-dtype bf16 --source-run decision01 --run-id t3smoke --seed 42
Use a new run ID without --smoke or --limit for the full CPU run.
"""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import platform
import resource
import sys
import time

if __name__ == "__main__":
    if "--cpu" in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import frozen_sweep as frozen
from attention.decision_train import sync, peak
from rank_audit import require, sha, report, write
import gpu_policy

dt, ranks = frozen.dt, frozen.ranks
WINDOW = dict(frozen.plan())["w4_early_euler"]
START, STOP = WINDOW["start"], WINDOW["end"]+1
PLANS = dict(B0=(1.,), euler=(.5, .5), bypass=(1., 0.), first05=(1., .05),
             first10=(1., .10), first20=(1., .20))
SITES = ("window", "suffix")
FIELDS = ("rms", "relative_drift", "cosine_distance", "decision_norm", "decision_relative_drift")


def first_pass(h, block, alpha):
    first = block(h)
    second = block(first)
    return torch.lerp(first.float(), second.float(), alpha).to(first.dtype)


class Replay(frozen.Frozen):
    window = WINDOW

    def forward(self, x, positions, name):
        if name in ("B0", "euler"):
            return super().forward(x, positions, len(PLANS[name]))
        core = self.base.model
        h = core.embed_tokens(x)
        pos = torch.arange(x.shape[1], device=x.device)[None]
        pe = core.rotary_emb(h, position_ids=pos)
        h = self.segment(h, 0, START, pe, pos)
        h = first_pass(h, lambda u: self.segment(u, START, STOP, pe, pos), PLANS[name][1])
        h = self.segment(h, STOP, 28, pe, pos)
        last = core.norm(h[torch.arange(len(x), device=x.device), positions[:, -1]])
        with torch.autocast(device_type=x.device.type, enabled=False):
            return last.float() @ self.base.lm_head.weight[32:36].float().T


def drift(h, baseline, ends):
    """One row per example. Exclude all right padding from both norms and differences."""
    n, length, width = h.shape
    mask = torch.arange(length, device=h.device)[None] <= ends[:, None]
    a, b = h.float(), baseline.float()
    def sum_tokens(x):
        return x.sum(-1).masked_fill(~mask, 0.).sum(-1)
    aa, bb = sum_tokens(a.square()), sum_tokens(b.square())
    delta = sum_tokens((a-b).square())
    cosine = sum_tokens(a*b) / (aa*bb).sqrt().clamp_min(1e-30)
    rows = torch.arange(n, device=h.device)
    x, y = a[rows, ends], b[rows, ends]
    return torch.stack([(aa/((ends+1)*width)).sqrt(), (delta/bb.clamp_min(1e-30)).sqrt(),
                        (1.-cosine).clamp_min(0.), x.norm(dim=-1),
                        (x-y).norm(dim=-1)/y.norm(dim=-1).clamp_min(1e-30)], dim=1)


@torch.no_grad()
def replay(net, ds, arrays, archived):
    batches, y, valid = ds
    device = y.device
    n, m = len(y), len(PLANS)
    require(np.array_equal(y.cpu().numpy(), arrays["gold"]), "Batch gold mismatch")
    require(np.array_equal(np.sort(np.concatenate([b[2].cpu().numpy() for b in batches])),
                           np.arange(n)), "Missing or repeated dev rows")
    require(archived.shape == (n, 4) and np.isfinite(archived).all(), "Invalid archive")
    z = np.empty((m, n, 4), np.float32)
    distances = np.empty((m, n, len(SITES), len(FIELDS)), np.float32)
    seconds = np.zeros(m)
    peaks = np.zeros(m)
    net.eval()
    # Retain references only. Copying, reductions and archive checks are outside timed forward.
    captured = []
    with ExitStack() as stack:
        layers = net.base.model.layers
        stack.enter_context(layers[STOP].register_forward_pre_hook(lambda mod, inputs: captured.append(inputs[0])))
        stack.enter_context(layers[27].register_forward_hook(lambda mod, inputs, output: captured.append(output)))
        for name in PLANS:
            with dt.autocast_ctx(device):
                net(*batches[0][:2], name)
            captured.clear()
        sync(device)
        for batch, (x, pos, ix) in enumerate(batches, 1):
            idx = ix.cpu().numpy()
            baseline = None
            for j, name in enumerate(PLANS):
                sync(device, reset=True)
                start = time.perf_counter()
                with dt.autocast_ctx(device):
                    output = net(x, pos, name)
                sync(device)
                seconds[j] += time.perf_counter()-start
                peaks[j] = max(peaks[j], peak(device))
                require(len(captured) == 2, "Unexpected layer visits")
                z[j, idx] = output.float().cpu().numpy()
                del output
                if name == "B0":
                    baseline = [h.cpu() for h in captured]
                    if device.type == "cuda":
                        require(np.array_equal(z[j, idx], archived[idx]), "CUDA B0 disagrees with dev.npz")
                if name == "bypass":
                    require(np.array_equal(z[j, idx], z[0, idx]), "Bypass logits changed")
                for site in range(len(SITES)):
                    ref = baseline[site].to(device)
                    if name == "bypass":
                        require(torch.equal(captured[site], ref), "Bypass hidden states changed")
                    distances[j, idx, site] = drift(captured[site], ref, pos[:, -1]).cpu().numpy()
                    del ref
                captured.clear()
            if batch == 1 or batch % 5 == 0 or batch == len(batches):
                print("batch", batch, "/", len(batches), "forward seconds", round(seconds.sum(), 2), flush=True)
    require(np.isfinite(z).all() and np.isfinite(distances).all(), "Nonfinite replay")
    arrays.update(names=np.array(list(PLANS)), logits=z, archive_logits=archived, hidden=distances,
                  sites=np.array(SITES), fields=np.array(FIELDS))
    padded = sum(x.numel() for x, _, _ in batches)
    costs = {}
    for j, (name, steps) in enumerate(PLANS.items()):
        depth = 28 + (len(steps)-1)*(STOP-START)
        costs[name] = dict(steps=list(steps), calls=len(steps), depth=depth, layer_tokens=padded*depth,
                           valid_layer_tokens=valid*depth, batch_count=len(batches),
                           seconds=float(seconds[j]), ms_per_sample=float(seconds[j]*1000/n),
                           peak_gib=float(peaks[j]) if device.type == "cuda" else None)
    return costs


def logit_change(z, baseline):
    delta = z.astype(np.float64)-baseline
    return dict(exact=bool(np.array_equal(z, baseline)), max_abs=float(np.abs(delta).max()),
                mean_abs=float(np.abs(delta).mean()), rms=float(np.sqrt((delta**2).mean())),
                changed=int(np.sum(z.argmax(-1) != baseline.argmax(-1))))


def analyze(arrays, costs, smoke):
    z, y, groups = arrays["logits"], arrays["gold"], arrays["groups"]
    scores = {name: ranks.rank_scores(row, y) for name, row in zip(PLANS, z, strict=True)}
    for key in scores["B0"]:
        arrays[key] = np.stack([s[key] for s in scores.values()])
    results, comparisons = {}, []
    for j, name in enumerate(PLANS):
        drift_means = {site: dict(zip(FIELDS, arrays["hidden"][j, :, i].mean(0, dtype=np.float64).tolist(),
                                      strict=True)) for i, site in enumerate(SITES)}
        base_hit, hit = scores["B0"]["rank"] == 1, scores[name]["rank"] == 1
        events = {"001": int((~base_hit & hit).sum()), "110": int((base_hit & ~hit).sum())}
        results[name] = dict(**costs[name], metrics=ranks.metrics(scores[name]), hidden=drift_means,
                             events=events, same_prediction=float(np.mean(scores[name]["pred"] == scores["B0"]["pred"])),
                             logits_vs_b0=logit_change(z[j], z[0]))
        for ref in (("B0", "euler") if name.startswith("first") else ("B0",)):
            if name == ref:
                continue
            a, b = ranks.stack([scores[name]]), ranks.stack([scores[ref]])
            comparison = ranks.transitions(b, a) if smoke else ranks.paired(b, a, groups)
            comparisons.append(dict(a=name, b=ref, **comparison))
    return results, comparisons


def render(meta):
    cpu = meta["environment"]["device"] == "cpu"
    diff = meta["archive_comparison"]
    lines = [f"# T3 首步完整回放 · {meta['source_run']} · seed {meta['seed']}", "",
             "限量冒烟，仅检查运行和数值，不作全量推断。" if meta["smoke"] else "全量开发集冻结回放。",
             f"共 {meta['n']} 题、{meta['stems']} 个题干。设备 {meta['environment']['device']}，"
             f"权重 {meta['precision']['base']}。所有配对均以本次同设备、同权重、同批次的前向结果计算。",
             ("CPU 和 CUDA 数值可能不同。相对归档 CUDA B0，"
              f"本次 B0 最大绝对分差 {diff['max_abs']:.7g}，换答 {diff['changed']} 题。"
              if cpu else "CUDA B0 已与原始 dev.npz 逐值匹配。"),
             "固定零起始闭区间 [6,9]，每次完整计算四层 G。首步完整后按给定步长混合第二次输出。"
             "旁路也执行两次 G，第二步权重为零，窗口出口、后缀出口与 logits 已逐值匹配本机 B0。",
             "", "|方案|步长|正确率 %|Top2 %|平均名次|NLL|Brier|ECE10|毫秒/题|峰值 GiB|层 token|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in meta["results"].items():
        m = r["metrics"]
        mem = "—" if cpu else f"{r['peak_gib']:.3f}"
        lines.append(f"|{name}|{r['steps']}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|{m['mean_rank']:.5f}|"
                     f"{m['nll']:.6f}|{m['brier']:.6f}|{m['ece10']:.6f}|{r['ms_per_sample']:.4f}|{mem}|{r['layer_tokens']}|")
    lines += ["", "每方案首批预热一次。逐批按表中顺序独立计时，包含留存隐藏张量的钩子，"
              "排除漂移统计与拷贝。层 token 含填充，显存为该方案各批前向的 PyTorch 分配峰值。"
              "CPU 不统计显存。ECE 使用 10 个等宽置信度区间。",
              "", "|方案|对照|准确率差 pp|95% 区间|改对|改错|换答|名次改善|名次下降|ΔNLL|ΔBrier|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in meta["comparisons"]:
        ci = c.get("bootstrap", {}).get("ci95", "—")
        lines.append(f"|{c['a']}|{c['b']}|{c['delta_pp']:+.4f}|{ci}|{c['fixed']}|{c['spoiled']}|"
                     f"{c['changed']}|{c['rank_better']}|{c['rank_worse']}|{c['delta_nll']:+.6f}|{c['delta_brier']:+.6f}|")
    lines += ["", "同权重下 B 与 L 均为本机 B0，故对 B0 的改对、改错分别对应 001、110。"
              "各方案累计步长不同，不能据此分离累计步长与分配方式的影响。"]
    if not meta["smoke"]:
        lines += ["", "准确率差按题干配对重采样 10,000 次，种子 62194，区间未校正多重比较。"]
    lines += ["", "相对本机 B0 分别统计窗口出口及第 28 层后归一化前的隐藏状态。"
              "全段仅含有效 token，每题相对漂移为差向量范数除以 B0 范数。表中各题等权。"
              "最大分差取所有题和选项的 logits 最大绝对变化。",
              "", "|方案|位置|全段 RMS|全段相对漂移|全段余弦距离|决策末位范数|末位相对漂移|最大分差|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in meta["results"].items():
        for site, h in r["hidden"].items():
            values = "|".join(f"{h[k]:.7g}" for k in FIELDS)
            lines.append(f"|{name}|{site}|{values}|{r['logits_vs_b0']['max_abs']:.7g}|")
    return "\n".join(lines) + "\n"


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--source-run", default="decision01")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--cpu-dtype", choices=["bf16", "fp32"])
    p.add_argument("--threads", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    if not args.cpu and (args.cpu_dtype or args.smoke or args.threads is not None):
        p.error("Smoke and CPU kernel options require --cpu")
    if args.limit is not None and not args.smoke:
        p.error("--limit requires --smoke")
    if args.smoke:
        args.limit = 8 if args.limit is None else args.limit
        if not 1 <= args.limit <= 64:
            p.error("Expected --limit 1..64")
    if args.cpu:
        args.cpu_dtype = args.cpu_dtype or "bf16"
    if args.threads is None:
        args.threads = 16 if args.cpu else 3
    if not 1 <= args.threads <= (os.cpu_count() or 1):
        p.error("Invalid thread count")
    return args


def run(args):
    if not args.cpu:
        require(getattr(gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = dt.select_device(args.cpu)
    if not args.cpu:
        require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected a single CUDA GPU")
    out = frozen.output_folder(args.run_id, args.source_run, args.seed)
    folder, cfg, source, dev, arrays, archive = frozen.source(args.source_run, args.seed)
    if args.smoke:
        dev, archive = dev[:args.limit], archive[:args.limit]
        arrays = {k: v[:args.limit] for k, v in arrays.items()}
    env = dt.tr.env_info(device, dt.tr.MODEL_DIR)
    env.update(threads=args.threads, cpu_capability=torch.backends.cpu.get_cpu_capability(),
               mkldnn=torch.backends.mkldnn.is_available(), machine=platform.machine())
    if args.cpu:
        precision = dict(base="bfloat16" if args.cpu_dtype == "bf16" else "float32",
                         autocast=None, readout="float32", deterministic=True)
    else:
        precision = dt.tr.precision_info(device, "P0")
        precision.update(deterministic=True, readout="float32",
                         cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"])
        require(precision == cfg["precision"] and report._environment(env) == report._environment(cfg["environment"]),
                "B0 precision or runtime mismatch")
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    if args.cpu_dtype == "bf16":
        # Keep RoPE frequency buffers in their original precision.
        lm.model.embed_tokens.bfloat16()
        lm.model.layers.bfloat16()
        lm.model.norm.bfloat16()
        lm.tie_weights()
    net = dt.reload_model(Replay(lm, "B0").to(device), folder/"best.pt").requires_grad_(False)
    require(sum(p.numel() for p in net.parameters()) == cfg["params"], "Parameter count mismatch")
    require(all(str(p.dtype) == "torch."+precision["base"] for p in net.parameters()), "Unexpected dtype")
    ds = dt.make_batches(dev, tok, device)
    costs = replay(net, ds, arrays, archive)
    results, comparisons = analyze(arrays, costs, args.smoke)
    with (out/"scores.npz").open("xb") as fp:
        np.savez_compressed(fp, **arrays)
    meta = dict(**vars(args), arm="B0", split="dev", n=len(dev), stems=len(np.unique(arrays["groups"])),
                source=source, source_model_sha256=cfg["model_sha256"], index_sha256=sha(report.INDEX),
                scores_sha256=sha(out/"scores.npz"), environment=env, precision=precision,
                code_sha256={p.name: sha(p) for p in (Path(__file__), Path(frozen.__file__),
                            Path(frozen.audit.__file__), Path(ranks.__file__), Path(report.__file__))},
                params=cfg["params"], training_updates=0, new_params=0, mode="block", cache=False,
                start=START, end=STOP-1, warmup_batches=1, exact_bypass=True, paired_baseline="local B0",
                archive_comparison=logit_change(arrays["logits"][0], archive),
                process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                results=results, comparisons=comparisons)
    write(out/"summary.json", meta)
    with (out/"report.md").open("x", encoding="utf8") as fp:
        fp.write(render(meta))
    print(out, flush=True)


if __name__ == "__main__":
    run(parse())
