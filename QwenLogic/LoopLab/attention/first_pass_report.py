"""Strict read-only three-seed T3 dev audit. Chinese Markdown to stdout."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_report as frozen
import rank_audit as rank
from verify_decision import GPU2, HERE, INDEX, ROOT, check, digest, match, read

SEEDS = (42, 43, 44)
HISTORICAL = {"t3replay01", "t201", "t401"}
CARDS = {GPU2: 2, "GPU-7b6ec12a-3f3a-ca59-5a19-97f0e8217406": 3,
         "GPU-9f0d8193-4669-b45d-d421-ca204276a14d": 4}


def physical_card(run, environment):
    number = CARDS.get(environment.get("visible_devices_env"))
    check(number in ((2,) if run in HISTORICAL else (3, 4)), f"Unexpected GPU for {run}")
    return number


def training_cards(run, config, evaluation):
    # Older training jobs were scheduled independently. Only their evaluation was pinned.
    timing = physical_card(run, evaluation["environment"])
    training = None if run in HISTORICAL else physical_card(run, config["environment"])
    return dict(eval_card=timing, train_card=training)


def cost_label(arm, resource):
    if resource["train_card"] is None:
        return arm
    return f"{arm}（训练卡 {resource['train_card']}，评测卡 {resource['eval_card']}）"


def timing_groups(cells):
    grouped = {}
    for seed, (_, results) in zip(SEEDS, cells, strict=True):
        grouped.setdefault(results["B0"]["eval_card"], []).append((seed, results))
    return grouped

PLAN = dict(B0=[1.], euler=[.5, .5], bypass=[1., 0.], first05=[1., .05],
            first10=[1., .10], first20=[1., .20])
SITES = ["window", "suffix"]
FIELDS = ["rms", "relative_drift", "cosine_distance", "decision_norm", "decision_relative_drift"]


def contrasts():
    for name in list(PLAN)[1:]:
        yield name, "B0"
        if name.startswith("first"):
            yield name, "euler"


def check_arrays(data, ids, gold, groups, base, euler):
    for key, axis in dict(ids=ids, gold=gold, groups=groups, names=list(PLAN), fields=FIELDS,
                          sites=SITES, archive_logits=base).items():
        check(np.array_equal(data[key], axis), f"{key} mismatch")
    z, h = data["logits"], data["hidden"]
    check(z.shape == (len(PLAN), len(ids), 4) and z.dtype == np.float32 and np.isfinite(z).all(), "Bad logits")
    check(h.shape == (len(PLAN), len(ids), 2, 5) and h.dtype == np.float32 and np.isfinite(h).all()
          and (h >= 0).all() and (h[..., 2] <= 2.00001).all() and (h[..., [0, 3]] > 0).all(), "Bad hidden")
    check(np.array_equal(z[0], base) and np.array_equal(z[2], base), "B0 or bypass mismatch")
    check(np.array_equal(z[1], euler), "Euler differs from frozen01")
    check(np.array_equal(h[0], h[2]) and not h[0, ..., [1, 2, 4]].any(), "Bypass hidden mismatch")
    scores = {k: rank.rank_scores(row, gold) for k, row in zip(PLAN, z, strict=True)}
    for key, values in rank.stack(list(scores.values())).items():
        check(np.array_equal(data[key], values), f"Inconsistent {key}")
    return scores, z, h


def change(z, base):
    delta = z.astype(np.float64)-base
    return dict(exact=bool(np.array_equal(z, base)), max_abs=float(np.abs(delta).max()),
                mean_abs=float(np.abs(delta).mean()), rms=float(np.sqrt((delta**2).mean())),
                changed=int(np.sum(z.argmax(1) != base.argmax(1))))


def audit(run, source, seed, ids, gold, groups, shared):
    frozen.audit("frozen01", source, seed, ids, gold, groups, shared)
    anchor = ROOT/"frozen01"/"B0"/f"s{seed}"
    ref = read(anchor/"summary.json")
    path = ROOT/run/"B0"/f"s{seed}"
    meta = read(path/"summary.json")
    code = {p.name: digest(p) for p in (HERE/"first_pass_replay.py", HERE/"frozen_sweep.py",
            HERE/"decision_report.py", HERE/"rank_audit.py", HERE.parent/"attention_report.py")}
    match(meta, run_id=run, source_run=source, seed=seed, arm="B0", split="dev", n=len(ids), stems=len(set(groups)),
          source=ref["source"], source_model_sha256=ref["source_model_sha256"], precision=ref["precision"],
          cpu=False, cpu_dtype=None, threads=3, smoke=False, limit=None, code_sha256=code,
          scores_sha256=digest(path/"scores.npz"), index_sha256=digest(INDEX), params=596049920,
          training_updates=0, new_params=0, mode="block", cache=False, start=6, end=9, warmup_batches=1,
          exact_bypass=True, paired_baseline="local B0")
    match(meta["environment"], threads=3)
    card = physical_card(run, meta["environment"])
    check(rank.report._environment(meta["environment"]) == shared["protocol"]["environment"], "Runtime mismatch")
    with np.load(anchor/"scores.npz", allow_pickle=False) as f, np.load(path/"scores.npz", allow_pickle=False) as data:
        z = f["logits"]
        scores, z, h = check_arrays(data, ids, gold, groups, z[0], z[f["names"].tolist().index("w4_early_euler")])
    match(meta, archive_comparison=change(z[0], z[0]))
    results = meta["results"]
    check(list(results) == list(PLAN), "Plan mismatch")
    for j, (key, steps) in enumerate(PLAN.items()):
        depth = 28 if key == "B0" else 32
        hit, original = scores[key]["rank"] == 1, scores["B0"]["rank"] == 1
        hidden = {k: dict(zip(FIELDS, h[j, :, i].mean(0, dtype=np.float64).tolist(), strict=True))
                  for i, k in enumerate(SITES)}
        match(results[key], steps=steps, calls=len(steps), depth=depth, layer_tokens=depth*328887,
              valid_layer_tokens=depth*shared["tokens"], metrics=rank.metrics(scores[key]), hidden=hidden,
              events={"001": int((~original & hit).sum()), "110": int((original & ~hit).sum())},
              same_prediction=float(np.mean(scores[key]["pred"] == scores["B0"]["pred"])),
              logits_vs_b0=change(z[j], z[0]))
        frozen.require_timing(results[key], len(ids))
    for c, (a, b) in zip(meta["comparisons"], contrasts(), strict=True):
        match(c, a=a, b=b, **rank.paired(rank.stack([scores[b]]), rank.stack([scores[a]]), groups))
    return scores, {key: dict(item, eval_card=card) for key, item in results.items()}


def render(run, source, cells, groups):
    scores = {k: rank.stack([s[k] for s, _ in cells]) for k in PLAN}
    lines = [f"# T3 首步完整回放 · {run}", "",
             f"开发集 {len(groups)} 题、{len(set(groups))} 个题干，种子顺序 42 / 43 / 44。"
             f"各自使用 {source} 的同种子 B0 权重，596,049,920 参数，无训练更新。"
             "单遍与两次调用的零步长旁路均逐值匹配独立 B0，Euler 逐值匹配 frozen01 同窗口。",
             "", "窗口为零起始闭区间 [6,9]。各方案从输入独立计算，首步完整后仅对第二次输出施加小步修正。"
             "两次调用方案计算量相同，累计步长不同。开发集经过多次使用，结果属于探索性分析。",
             "", "|方案|步长|逐种子正确数|准确率 %|Top2 %|平均名次|NLL|Brier|最大概率|ECE10|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, s in scores.items():
        m = rank.metrics(s)
        counts = " / ".join(map(str, (s["rank"] == 1).sum(1)))
        lines.append(f"|{k}|{PLAN[k]}|{counts}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|{m['mean_rank']:.5f}|"
                     f"{m['nll']:.6f}|{m['brier']:.6f}|{m['confidence']:.6f}|{m['ece10']:.6f}|")
    lines += ["", "ECE10 汇集三种子题次，使用十个等宽置信度箱。按同题平均种子差，再按题干配对重采样"
              " 10,000 次，随机种子 62194。逐项区间未校正多重比较，不涵盖全部训练随机性。"
              "本机 B0 与浅预算相同，对 B0 的改对为 001，改错为 110。计数按三种子题次合计。",
              "", "|方案 − 对照|逐种子差 pp|均差 pp|95% 区间|改对|改错|同答 %|名次升/降|ΔNLL|ΔBrier|",
              "|---|---|---:|---|---:|---:|---:|---|---:|---:|"]
    for a, b in contrasts():
        d = rank.paired(scores[b], scores[a], groups)
        p = d["bootstrap"]
        each = " / ".join(f"{x:+.4f}" for x in p["each"])
        lines.append(f"|{a} − {b}|{each}|{p['pp']:+.4f}|{p['ci95']}|{d['fixed']}|{d['spoiled']}|"
                     f"{100-p['answer_change_rate']:.4f}|{d['rank_better']}/{d['rank_worse']}|"
                     f"{d['delta_nll']:+.6f}|{d['delta_brier']:+.6f}|")
    lines += ["", "窗口出口与末层归一化前均排除右填充。相对漂移按差向量范数除以 B0 范数逐题计算，"
              "表中取题次均值。分差为四选项 logits 相对 B0 的绝对变化。",
              "", "|方案|位置|全段 RMS|相对漂移|余弦距离|末位范数|末位相对漂移|平均分差|最大分差|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in PLAN:
        rs = [r[k] for _, r in cells]
        for site in SITES:
            values = "|".join(f"{np.mean([r['hidden'][site][f] for r in rs]):.7g}" for f in FIELDS)
            lines.append(f"|{k}|{site}|{values}|{np.mean([r['logits_vs_b0']['mean_abs'] for r in rs]):.6g}|"
                         f"{max(r['logits_vs_b0']['max_abs'] for r in rs):.6g}|")
    by_card = timing_groups(cells)
    if len(by_card) > 1:
        lines += ["", "不同物理卡分别汇总计时，延迟只在同卡内比较。"]
    for card, samples in by_card.items():
        if len(by_card) > 1:
            lines += ["", "### 种子 " + " / ".join(str(seed) for seed, _ in samples)]
        lines += ["", f"物理卡 {card} 首批预热，36 批独立前向。含隐藏张量钩子，排除诊断拷贝和统计。"
                  "有效与填充层 token 均按单个种子计算，显存为 PyTorch 前向分配峰值。",
                  "", "|方案|层数|有效层 token|含填充层 token|逐种子秒|平均毫秒/题|峰值 GiB|",
                  "|---|---:|---:|---:|---|---:|---:|"]
        for k in PLAN:
            rs = [r[k] for _, r in samples]
            x = rs[0]
            seconds = " / ".join(f"{r['seconds']:.4f}" for r in rs)
            lines.append(f"|{k}|{x['depth']}|{x['valid_layer_tokens']}|{x['layer_tokens']}|{seconds}|"
                         f"{np.mean([r['ms_per_sample'] for r in rs]):.5f}|{max(r['peak_gib'] for r in rs):.3f}|")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="t3replay01")
    p.add_argument("--source-run", default="decision01")
    args = p.parse_args()
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", k) for k in vars(args).values()), "Bad run ID")
    rows = rank.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    gold, groups = (np.array([r[k] for r in rows]) for k in ("answer", "stem_group"))
    check(len(rows) == len(set(ids)) == 1562 and len(set(groups)) == 1546, "Invalid dev index")
    shared = {}
    cells = [audit(args.run_id, args.source_run, s, ids, gold, groups, shared) for s in SEEDS]
    print(render(args.run_id, args.source_run, cells, groups))


if __name__ == "__main__":
    main()
