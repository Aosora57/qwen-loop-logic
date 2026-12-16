"""Read-only CPU audit for T2 continuations and the matched T3F first-pass control."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_audit as baseline
import first_pass_report as replay
import frozen_report as frozen
import permutation as perm
import rank_audit as rank
import verify_decision as verify
from decision_errors import verified
from verify_decision import HERE, INDEX, REPO, ROOT, check, digest, match, read

ARMS = ("T2A", "T2B", "T2C", "T2D", "T3F")
BASE = 596049920
PADDED = 2499425
FROZEN = {"T2B": "euler", "T3F": "first10"}


def spec(arm):
    check(arm in ARMS, "Unknown arm")
    if arm == "T2A":
        return dict(verify.strategy("B0"), joint_budgets=[1], window=None)
    window = frozen.PLAN["w4_early_euler"]
    if arm == "T3F":
        window = dict(window, method="first_pass", alpha=[1., .10])
    return dict(verify.strategy("E0"), budgets=[1, 2], joint_budgets=[1, 2], selection_budget=2, window=window)


def recipe(arm, base):
    directions = {"T2C": "correct_B0_to_K1", "T2D": "correct_confident_K1_to_K2"}
    return dict(base, epochs=1, lr=1e-6, microbatch_token_budget=2350, optimizer_reset=True,
                selection="fixed_epoch_1", aux_weight=.1 if arm in directions else 0., temperature=1.,
                threshold=.8, direction=directions.get(arm, "none"),
                budget_sampling="fixed K1" if arm == "T2A" else "independent K1,K2; mean loss")


def sources(*names):
    return {str((HERE/name).relative_to(REPO)): digest(HERE/name) for name in names}


def teacher_metrics(z, gold):
    s = rank.rank_scores(z, gold)
    m = rank.metrics(s)
    hit, confident = s["rank"] == 1, s["confidence"] > .99
    wrong = ~hit & confident
    return dict(m, correct=int(hit.sum()), errors=int((~hit).sum()), trigger_fraction=float(hit.mean()),
                over99=int(confident.sum()), wrong_over99=int(wrong.sum()),
                wrong_over99_share_of_errors=float(wrong.sum()/max(1, (~hit).sum())),
                confidence_minus_accuracy=m["confidence"]-m["top1"],
                wrong_over99_nll_share=float(s["nll"][wrong].sum()/max(1e-30, s["nll"].sum())))


def cache(cache_run, base, protocol, facts):
    sys.path.insert(0, str(REPO/"QwenLogic"))
    import corpus
    rows = corpus.load()[0]
    check(len(rows) == 12126, "Training set changed")
    folder = ROOT/cache_run/"B0"/f"s{base['seed']}"
    meta = read(folder/"summary.json")
    path = folder/"teacher.npz"
    ref = dict(checkpoint=base["sha256"]["best.pt"], config=base["sha256"]["config.json"],
               train=base["sha256"]["train.json"], chosen=base["chosen"])
    match(meta, run_id=cache_run, source_run=base["run_id"], seed=base["seed"], arm="B0",
          split="train", n=len(rows), teacher=ref, temperature=1., orders=perm.NAMES,
          script_sha256=sources("tree_distill.py", "permutation.py"))
    info = meta["provenance"]
    match(info, precision=protocol["precision"], data_manifest=facts["manifest"],
          model_sha256=facts["model"], source_sha256=base["source_sha256"])
    check(rank.report._environment(info["environment"]) == protocol["environment"], "Teacher runtime")
    gold = np.array([r["answer"] for r in rows])
    hashes = [hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest() for r in rows]
    with np.load(io.BytesIO(verified(path, meta["cache_sha256"])), allow_pickle=False) as data:
        for key, axis in dict(gold=gold, orders=perm.ORDERS, row_sha256=hashes,
                              ids=[str(r["example_id"]) for r in rows]).items():
            check(np.array_equal(data[key], axis), "Teacher axis mismatch "+key)
        z = data["position_logits"]
        check(z.dtype == np.float32 and z.shape == (12126, 4, 4) and np.isfinite(z).all(), "Teacher scores")
        metrics = teacher_metrics(z[:, 0].copy(), gold)
    costs = meta["costs"]
    check(set(costs) == set(perm.NAMES), "Teacher orders")
    for c in costs.values():
        check(c["batch_count"] == 267 and c["seconds"] > 0 and c["peak_gib"] > 0
              and c["layer_tokens"] >= 28*c["train_tokens"] > 0
              and abs(c["ms_per_sample"]-1000*c["seconds"]/12126) < .0001, "Teacher costs")
    match(costs["ABCD"], layer_tokens=28*PADDED, train_tokens=2492412)
    return dict(cache_run=cache_run, cache_sha256=meta["cache_sha256"], summary_sha256=digest(folder/"summary.json"),
                teacher=ref, source="position_logits[:,0,:]", order="ABCD", split="train", metrics=metrics,
                cost=costs["ABCD"], cache_four_orders_seconds_including_tokenization=meta["seconds_including_tokenization"],
                cache_four_orders_layer_tokens=sum(c["layer_tokens"] for c in costs.values()))


def check_epoch(arm, t, scores, teacher, sunk):
    budgets = spec(arm)["budgets"]
    tokens = PADDED*(28 if arm == "T2A" else 60)
    match(t, updates=267, train_tokens=2492412, layer_tokens=tokens, selection_k=budgets[-1],
          chosen=1, micro_scale=1., new_param_delta={}, new_param_grads={})
    check(len(t["history"]) == 1 and t["device"] in ("cuda", "cuda:0")
          and 0 < t["total_seconds"] < np.inf and 0 < t["peak_gib"] < np.inf, "Fixed endpoint required")
    row = t["history"][0]
    match(row, epoch=1, selected=True, peak=t["peak_gib"], seconds=t["total_seconds"], layer_tokens=tokens,
          budget_hist=[267 if i in budgets else 0 for i in range(5)], dev=row["dev_by_budget"][str(budgets[-1])])
    check(set(row["dev_by_budget"]) == set(map(str, budgets)), "Endpoint budgets")
    for k, score in scores.items():
        d = row["dev_by_budget"][str(k)]
        hit = score["rank"] == 1
        match(d, correct=int(hit.sum()), n=len(hit))
        check(abs(d["pct"]-100*hit.mean()) <= .000101 and
              all(abs(d[f]-score[f].mean()) <= 2.1e-6 for f in ("nll", "brier")), "Reloaded metrics changed")
    a = row["aux"]
    match(a, n=12126)
    check(all(np.isfinite(v) for v in a.values()) and a["base_loss"] > 0 and 0 <= a["active"] <= 1
          and -1e-6 <= a["weighted_aux_loss"] <= .1*a["kl"] + 1e-6
          and abs(row["loss"] - a["base_loss"] - a["weighted_aux_loss"]) < 1e-8, "Loss accounting")
    if arm == "T2C":
        match(a, active=teacher["metrics"]["trigger_fraction"])
    elif arm != "T2D":
        match(a, active=0., kl=0., weighted_aux_loss=0.)
    extra = teacher["cost"] if teacher else dict(seconds=0., layer_tokens=0)
    increment = dict(seconds=t["total_seconds"], layer_tokens=tokens)
    def combine(*parts):
        return dict(seconds=round(sum(p["seconds"] for p in parts), 4),
                    layer_tokens=sum(p["layer_tokens"] for p in parts))
    match(t["cost"], b0=sunk, increment=increment, cache_abcd=extra, training_total=combine(sunk, increment),
          full_with_abcd=combine(sunk, increment, extra))


def load(run, arm, rows, base, shared, teacher=None):
    seed = base["seed"]
    folder = ROOT/run/arm/f"s{seed}"
    c, t, ev = [read(folder/f) for f in ("config.json", "train.json", "eval_dev.json")]
    hashes = {f: digest(folder/f) for f in ("config.json", "train.json", "dev.npz", "best.pt")}
    strategy = spec(arm)
    budgets = strategy["budgets"]
    protocol, facts = shared["protocol"], shared["validation"]
    files = dict(base["source_sha256"], **sources("preserve_train.py", "frozen_sweep.py"))
    if arm == "T2C":
        files.update(sources("tree_distill.py", "permutation.py"))
        check(teacher is not None, "Missing original-order teacher")
    if arm == "T3F":
        files.update(sources("first_pass_replay.py"))
    sunk = dict(seconds=base["train_seconds"], layer_tokens=base["layer_tokens"])
    init = dict(run_id=base["run_id"], arm="B0", seed=seed, chosen=base["chosen"],
                sha256=base["sha256"], k1_exact=True, cost=sunk)
    for obj in (c, t, ev):
        match(obj, run_id=run, seed=seed, arm=arm, deterministic=True, head="letter",
              params=BASE, new_params=0, initialization=init, teacher=teacher)
    for obj in (c, t):
        match(obj, short=False, smoke=False, gate_path="P0", base_params=BASE)
    for obj in (c, ev):
        match(obj, budgets=budgets, tree=None, precision=protocol["precision"],
              model_sha256=facts["model"], source_sha256=files)
        check(rank.report._environment(obj["environment"]) == protocol["environment"], "Runtime mismatch")
    for obj in (t, ev):
        match(obj, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"])
    match(c, **strategy, arm_spec=strategy, mode="causal", tied_embeddings=True, projection_width=None,
          new_param_names=[], trainable_tensors=310, hyperparameters=recipe(arm, base["hyperparameters"]))
    match(c["data"], train=12126, dev=len(rows), train_tokens=2492412, manifest=facts["manifest"])
    cards = replay.training_cards(run, c, ev)
    match(ev, split="dev", n=len(rows), device=t["device"], train_sha256=hashes["train.json"],
          eval_index_sha256=digest(INDEX), dev_sha256=hashes["dev.npz"],
          validation=dict(finite=True, ids_match=True, gold_match=True, budget_order=budgets))
    timing = ev["latency"]
    check(set(timing) == set(map(str, budgets)), "Invalid timing keys")
    for item in timing.values():
        frozen.require_timing(item, len(rows))
    match(ev, peak_gib=max(x["peak_gib"] for x in timing.values()),
          seconds_total=sum(x["seconds"] for x in timing.values()))
    with np.load(io.BytesIO(verified(folder/"dev.npz", hashes["dev.npz"])), allow_pickle=False) as data:
        ids, y, z = data["ids"], data["gold"], data["logits"]
    check(z.dtype == np.float32 and ids.shape == y.shape == (len(rows),) and y.dtype.kind in "iu", "Dev arrays")
    rank.report.validate_score_arrays(ids, y, z, rows, budgets)
    scores = {k: rank.rank_scores(z[:, j], y) for j, k in enumerate(budgets)}
    check_epoch(arm, t, scores, teacher, sunk)
    return scores, dict(**cards, timing=timing, cost=t["cost"], peak=t["peak_gib"], teacher=teacher,
                        active=t["history"][0]["aux"]["active"])


def contrasts(arms):
    for arm in arms:
        lo = arm+"@1"
        yield lo, "B0"
        if arm == "T2A":
            continue
        hi = arm+"@2"
        yield hi, "B0"
        yield hi, lo
        if "T2A" in arms:
            yield lo, "T2A@1"
            yield hi, "T2A@1"
        if "T2B" in arms and arm != "T2B":
            yield lo, "T2B@1"
            yield hi, "T2B@2"
        if arm in FROZEN:
            yield hi, FROZEN[arm]


def events(scores, arm):
    b = scores["B0"]["rank"] == 1
    l = scores[arm+"@1"]["rank"] == 1
    d = scores[arm+"@2"]["rank"] == 1 if arm != "T2A" else l
    return baseline.decompose(baseline.combination(b, l, d))


def render(args, cells, groups):
    scores = {k: rank.stack([data[k] for data, _ in cells]) for k in cells[0][0]}
    resources = {arm: [r[arm] for _, r in cells] for arm in args.arms}
    lines = [f"# 保留单遍判断与增量训练 · {args.run_id}", "",
             f"开发集 {len(groups)} 题、{len(set(groups))} 个题干，种子顺序 {' / '.join(map(str,args.seeds))}。"
             f"从 {args.source_run} 同种子 B0 已选检查点初始化，核对起始 K1 逐值匹配记录和全部权重摘要。"
             "全参 596,049,920 个，重置 AdamW，峰值学习率 1e−6，固定一轮 267 步。"
             "T2A 只训练单遍。双预算组独立运行 K1 和 K2，监督损失各占一半。",
             "", "T2B 使用 [6,9] 整块 Euler。T2C 在 B0 训练集答对时增加教师到 K1 的 KL，"
             "T2D 在 K1 答对且置信度不低于 0.8 时增加 K1 到 K2 的 KL。"
             f"T3F 采用首步完整、第二步 0.10 的更新。冻结对照来自 {args.replay_run} 的同种子 B0。",
             "", "|模型@预算|逐种子正确数|准确率 %|Top2 %|平均名次|NLL|Brier|最大概率|ECE10|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, s in scores.items():
        m = rank.metrics(s)
        counts = " / ".join(map(str, (s["rank"] == 1).sum(1)))
        lines.append(f"|{key}|{counts}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|{m['mean_rank']:.5f}|"
                     f"{m['nll']:.6f}|{m['brier']:.6f}|{m['confidence']:.6f}|{m['ece10']:.6f}|")
    lines += ["", "准确率差先在同题上取种子平均，再按题干配对重采样 10,000 次，随机种子 62194。"
              "区间未校正多重比较，也不涵盖全部训练随机性。同开发集多次筛选，结果仅供探索。"
              "ECE10 汇集所有题次，按最大概率分十个等宽箱。",
              "", "|方案 − 对照|逐种子差 pp|均差 pp|95% 区间|改对|改错|净增|同答 %|ΔNLL|ΔBrier|",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for a, b in contrasts(args.arms):
        m = rank.paired(scores[b], scores[a], groups)
        boot = m["bootstrap"]
        each = " / ".join(f"{x:+.4f}" for x in boot["each"])
        lines.append(f"|{a} − {b}|{each}|{boot['pp']:+.4f}|{boot['ci95']}|{m['fixed']}|{m['spoiled']}|"
                     f"{m['fixed']-m['spoiled']:+d}|{100-boot['answer_change_rate']:.4f}|"
                     f"{m['delta_nll']:+.6f}|{m['delta_brier']:+.6f}|")
    lines += ["", "## 正误去向", "", "位序依次为原始 B0、继续训练后的 K1、主预算。1 表示正确。"
              "T2A 主预算也为 K1。101 为恢复，001 为新增纠错，110 为破坏共同正确。各列合计题次。",
              "", "|组别|000|001|010|011|100|101|110|111|净恢复|净新增|主−浅|主−B0|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in args.arms:
        d = events(scores, arm)
        counts = "|".join(str(d["counts"][b]) for b in baseline.BITS)
        lines.append(f"|{arm}|{counts}|{d['net_recovery']:+d}|{d['net_new']:+d}|"
                     f"{d['deep_minus_low']:+d}|{d['deep_minus_b0']:+d}|")
    base_card = replay.CARDS[cells[0][1]["B0"]["eval_gpu"]]
    timing_note = (f"评测为物理卡 {base_card} 的 36 批独立前向，" if args.run_id in replay.HISTORICAL else
                   f"B0 评测来自物理卡 {base_card}，其余组逐行标卡。各组均为 36 批独立前向，跨卡延迟不作比较。")
    lines += ["", "## 训练和推理成本", "", "下表每行对应一个种子。秒数与含填充层 token 成对列出。"
              "全程按 B0 已用成本、增量训练和所需教师原序缓存相加。T2C 复用既有缓存，另列完整四序生成成本。"
              f"{timing_note}延迟按毫秒/题计。显存为 PyTorch 分配峰值 GiB。",
              "", "|组别|种子|B0|增量|原序缓存|全程|训练峰值|K1 延迟|K2 延迟|评测峰值|KL 触发 %|",
              "|---|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for seed, (_, record) in zip(args.seeds, cells, strict=True):
        base = record["B0"]
        tm = base["latency"]["1"]
        cost = f"{base['train_seconds']:.4f} / {base['layer_tokens']}"
        lines.append(f"|B0|{seed}|{cost}|—|—|{cost}|{base['train_peak_gib']:.3f}|"
                     f"{tm['ms_per_sample']:.4f}|—|{tm['peak_gib']:.3f}|—|")
    for arm, rows in resources.items():
        for seed, r in zip(args.seeds, rows, strict=True):
            costs = [r["cost"][k] for k in ("b0", "increment", "cache_abcd", "full_with_abcd")]
            cost = "|".join(f"{c['seconds']:.4f} / {c['layer_tokens']}" for c in costs)
            timings = r["timing"]
            deep = f"{timings['2']['ms_per_sample']:.4f}" if "2" in timings else "—"
            peak = max(t["peak_gib"] for t in timings.values())
            lines.append(f"|{replay.cost_label(arm, r)}|{seed}|{cost}|{r['peak']:.3f}|{timings['1']['ms_per_sample']:.4f}|"
                         f"{deep}|{peak:.3f}|{100*r['active']:.4f}|")
    lines += ["", "每种子全量开发集推理含填充层 token 为 K1 9,208,836、K2 10,524,384。"]
    if any(arm in FROZEN for arm in args.arms):
        label = f"（物理卡 {base_card}）" if args.replay_run in replay.HISTORICAL and args.run_id not in replay.HISTORICAL else ""
        lines += ["", f"冻结对照{label}单独计时，含隐藏状态钩子，不能直接与常规评测比较延迟。",
                  "", "|冻结对照|种子|毫秒/题|峰值 GiB|含填充层 token|",
                  "|---|---|---:|---:|---:|"]
        for seed, (_, record) in zip(args.seeds, cells, strict=True):
            for arm in args.arms:
                if arm in FROZEN:
                    ref = FROZEN[arm]
                    r = record["frozen"][ref]
                    label = ref if args.replay_run in replay.HISTORICAL else f"{ref}（评测卡 {r['eval_card']}）"
                    lines.append(f"|{label}|{seed}|{r['ms_per_sample']:.4f}|{r['peak_gib']:.3f}|{r['layer_tokens']}|")
    if "T2C" in resources:
        lines += ["", "## 原序教师", "", "按训练行号与内容哈希复核原序 ABCD 分数，保留全部训练题。"
                  "教师正确时启用蒸馏，按全批归一化。四序缓存耗时含分词。",
                  "", "|种子|正确/总数|最大概率均值|错误时置信度|ECE10|NLL|错且概率 >99%|四序秒|四序层 token|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for seed, row in zip(args.seeds, resources["T2C"], strict=True):
            teacher = row["teacher"]
            m = teacher["metrics"]
            lines.append(f"|{seed}|{m['correct']}/{m['n']}|{m['confidence']:.6f}|{m['wrong_confidence']:.6f}|"
                         f"{m['ece10']:.6f}|{m['nll']:.6f}|{m['wrong_over99']}|"
                         f"{teacher['cache_four_orders_seconds_including_tokenization']:.4f}|"
                         f"{teacher['cache_four_orders_layer_tokens']}|")
    return "\n".join(lines)


def build(args):
    check(len(set(args.seeds)) == len(args.seeds) and set(args.seeds) <= set(replay.SEEDS)
          and len(set(args.arms)) == len(args.arms), "Invalid seed or repeated arm")
    names = (args.run_id, args.source_run, args.cache_run, args.replay_run)
    check(len(set(names)) == len(names) and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s) for s in names),
          "Invalid input folders")
    rows = rank.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    gold, groups = (np.array([r[k] for r in rows]) for k in ("answer", "stem_group"))
    check(len(set(ids)) == len(ids) == 1562 and len(set(groups)) == 1546, "Invalid dev index")
    shared, cells = {}, []
    for seed in args.seeds:
        anchors, frozen_cost = replay.audit(args.replay_run, args.source_run, seed, ids, gold, groups, shared)
        base = read(ROOT/args.replay_run/"B0"/f"s{seed}"/"summary.json")["source"]
        match(base["hyperparameters"], micro_scale=1.)
        match(base, layer_tokens=PADDED*28*3)
        frozen.require_timing(base["latency"]["1"], len(rows))
        data, resources = {"B0": anchors["B0"]}, dict(B0=base, frozen=frozen_cost)
        for arm in args.arms:
            teacher = cache(args.cache_run, base, shared["protocol"], shared["validation"]) if arm == "T2C" else None
            scores, resources[arm] = load(args.run_id, arm, rows, base, shared, teacher)
            data.update({f"{arm}@{k}": s for k, s in scores.items()})
            if arm in FROZEN:
                data[FROZEN[arm]] = anchors[FROZEN[arm]]
        cells.append((data, resources))
    return render(args, cells, groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="t201")
    p.add_argument("--source-run", default="decision01")
    p.add_argument("--replay-run", default="t3replay01")
    p.add_argument("--cache-run", default="s5cache01")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:3]))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    print(build(p.parse_args()))


if __name__ == "__main__":
    main()
