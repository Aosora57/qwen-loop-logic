"""Read-only CPU audit of frozen B0 windows. Writes Chinese Markdown to stdout."""
import argparse
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_audit as rank
from verify_decision import (GPU2, HERE, INDEX, ROOT, audit_cell, check, digest, match,
                             read, validate_inputs)

WINDOWS = [(4, 6, "early"), (4, 12, "middle"), (4, 18, "late"),
           (10, 3, "early"), (10, 9, "middle"), (10, 15, "late")]
PLAN = {"B0": dict(width=0, method="single", calls=1)}
for width, start, pos in WINDOWS:
    for method, beta in (("euler", 0.), ("heavy_ball", .5)):
        PLAN[f"w{width}_{pos}_{method}"] = dict(width=width, start=start, end=start+width-1,
            position=pos, method=method, alpha=.5, beta=beta, calls=2)


def pairs():
    for name in list(PLAN)[1:]:
        yield "vs_B0", name, "B0"
    for width, _, pos in WINDOWS:
        yield "momentum", f"w{width}_{pos}_heavy_ball", f"w{width}_{pos}_euler"
    for m in ("euler", "heavy_ball"):
        for w in (4, 10):
            for a, b in combinations(("early", "middle", "late"), 2):
                yield "position", f"w{w}_{b}_{m}", f"w{w}_{a}_{m}"
        for pos in ("early", "middle", "late"):
            yield "width", f"w10_{pos}_{m}", f"w4_{pos}_{m}"


def check_arrays(data, ids, gold, groups, original):
    for key, expected in (("names", list(PLAN)), ("ids", ids), ("gold", gold), ("groups", groups)):
        check(np.array_equal(data[key], expected), f"Unexpected {key} axis")
    z = data["logits"]
    check(z.dtype == np.float32 and z.shape == (13, len(ids), 4) and np.isfinite(z).all(), "Bad logits")
    check(np.array_equal(z[0], original), "B0 K1 differs from dev.npz")
    return {name: rank.rank_scores(x, gold) for name, x in zip(PLAN, z, strict=True)}


def audit(run, source_run, seed, ids, gold, groups, shared):
    folder = ROOT / run / "B0" / f"s{seed}"
    source = ROOT / source_run / "B0" / f"s{seed}"
    meta = read(folder / "summary.json")
    c = read(source / "config.json")
    env = rank.report._environment(meta["environment"])
    protocol = dict(precision=meta["precision"], micro_scale=c["hyperparameters"]["micro_scale"], environment=env)
    check(protocol == shared.setdefault("protocol", protocol), "Different B0 protocols")
    match(meta["environment"], visible_devices_env=GPU2)
    match(meta["precision"], deterministic=True)
    match(meta, run_id=run, source_run=source_run, seed=seed, arm="B0", split="dev", n=len(ids),
          stems=len(set(groups)), index_sha256=digest(INDEX), training_updates=0, new_params=0,
          same_eval_gpu=True, params=596049920, warmup_batches=1, mode="block", cache=False, exact_k1_replay=True,
          code_sha256={f: digest(HERE / f) for f in ("frozen_sweep.py", "decision_report.py", "rank_audit.py")})
    validation = dict(model=meta["source_model_sha256"], manifest=c["data"]["manifest"])
    check(validation == shared.setdefault("validation", validation), "Different model or data")
    if "checked" not in shared:
        validate_inputs(shared)
        shared["checked"] = True
    audit_cell(ROOT / source_run, shared, "B0", seed, meta["source"], ids, gold, shared)
    with np.load(source / "dev.npz", allow_pickle=False) as base, np.load(folder / "scores.npz", allow_pickle=False) as data:
        items = check_arrays(data, ids, gold, groups, base["logits"][:, 0])
    md = (folder / "report.md").read_text("utf8").splitlines()
    check(list(meta["results"]) == list(PLAN), "Unexpected sweep")
    timings = {}
    for name, spec in PLAN.items():
        result = meta["results"][name]
        m = rank.metrics(items[name])
        depth = 28 + spec["width"]
        tokens = meta["results"]["B0"]["valid_layer_tokens"] // 28
        check(0 < tokens <= 328887 and tokens == shared.setdefault("tokens", tokens), "Token mismatch")
        match(result, **spec, depth=depth, metrics=m, layer_tokens=328887*depth, valid_layer_tokens=tokens*depth)
        t = result["timing"]
        require_timing(t, len(ids))
        timings[name] = t["ms_per_sample"]
        interval = "—" if name == "B0" else f"[{spec['start']}, {spec['end']}]"
        line = (f"|{name}|{interval}|{depth}|{result['layer_tokens']}|{100*m['top1']:.4f}|"
                f"{m['nll']:.6f}|{m['brier']:.6f}|{t['ms_per_sample']:.4f}|{t['peak_gib']:.3f}|")
        check(line in md, f"report.md {name}")
    expected = list(pairs())
    comparisons = {(r["kind"], r["a"], r["b"]): r for r in meta["comparisons"]}
    check(len(meta["comparisons"]) == len(expected) and set(comparisons) == set(expected), "Contrast list mismatch")
    for kind, a, b in expected:
        v = rank.paired(rank.stack([items[b]]), rank.stack([items[a]]), groups)
        match(comparisons[kind, a, b], **v)
        ci = v["bootstrap"]
        line = (f"|{a}|{b}|{ci['pp']:+.4f}|{ci['ci95']}|{v['fixed']}|{v['spoiled']}|{v['changed']}|"
                f"{ci['answer_change_rate']:.4f}|{v['delta_nll']:+.6f}|{v['delta_brier']:+.6f}|")
        check(line in md, f"report.md {a} - {b}")
    return items, timings


def require_timing(t, n):
    check(t["batch_count"] == 36 and 0 < t["peak_gib"] < 32 and t["seconds"] > 0
          and abs(t["seconds"]*1000/n - t["ms_per_sample"]) < .0001, "Inconsistent timing")


def render(run, source, seeds, groups, cells):
    scores = {name: rank.stack([items[name] for items, _ in cells]) for name in PLAN}
    times = {name: np.mean([tm[name] for _, tm in cells]) for name in PLAN}
    metrics = {name: rank.metrics(s) for name, s in scores.items()}
    base = metrics["B0"]
    lines = [f"# 冻结 B0 窗口复核 · {run}", "",
             f"源权重 {source}，种子按 {' / '.join(map(str, seeds))} 排列。每种子 dev {len(groups)} 题、"
             f"{len(set(groups))} 个题干组。K1 与源分数逐值相同，权重、指标及物理卡 2 UUID 校验通过。", "",
             f"B0 平均准确率 {100*base['top1']:.4f}%，NLL {base['nll']:.6f}，Brier {base['brier']:.6f}，"
             f"本轮平均 {times['B0']:.4f} 毫秒/题。窗口按零起始闭区间编号，连续块计算两次，步长 0.5。", "",
             "准确率差单位为百分点。各项先对同题各种子差值取均值，再按题干组配对重采样 10,000 次"
             "（种子 62194）。区间未校正多重比较，不含全部训练随机性。耗时为各次独立计时的均值。"]
    for kind, title in (("vs_B0", "窗口方案减 B0"), ("momentum", "同窗口 Heavy-ball 减 Euler")):
        lines.extend(["", f"## {title}", "",
                      "|窗口|方法|各种子差|均差|95% 区间|准确率 %|NLL|ΔNLL|Brier|ΔBrier|毫秒/题|Δ毫秒/题|",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"])
        for family, a, b in pairs():
            if family != kind:
                continue
            spec, m = PLAN[a], metrics[a]
            p = rank.paired(scores[b], scores[a], groups)
            bc = p["bootstrap"]
            each = " / ".join(f"{v:+.4f}" for v in bc["each"])
            method = "Euler" if spec["beta"] == 0 else "Heavy-ball"
            lines.append(f"|[{spec['start']}, {spec['end']}]|{method}|{each}|{bc['pp']:+.4f}|{bc['ci95']}|"
                         f"{100*m['top1']:.4f}|{m['nll']:.6f}|{p['delta_nll']:+.6f}|{m['brier']:.6f}|"
                         f"{p['delta_brier']:+.6f}|{times[a]:.4f}|{times[a]-times[b]:+.4f}|")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="frozen01")
    p.add_argument("--source-run", default="decision01")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = p.parse_args()
    check(len(set(args.seeds)) == len(args.seeds) and min(args.seeds) >= 0, "Invalid seeds")
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", x) for x in (args.run_id, args.source_run)), "Bad ID")
    rows = rank.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    check(len(set(ids)) == len(rows) == 1562, "Incomplete dev")
    gold = np.array([r["answer"] for r in rows])
    groups = np.array([r["stem_group"] for r in rows])
    shared = {}
    cells = [audit(args.run_id, args.source_run, seed, ids, gold, groups, shared) for seed in args.seeds]
    print(render(args.run_id, args.source_run, args.seeds, groups, cells))


if __name__ == "__main__":
    main()
