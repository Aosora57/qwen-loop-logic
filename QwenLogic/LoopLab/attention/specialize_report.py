"""Read-only CPU checks and paired dev report for S1A and S1S against decision01.

From LoopLab: python attention/specialize_report.py --run-id s1pilot01 --source-run decision01
    --seeds 42 --output-dir ../../.local/attention/s1pilot01/reports/dev42
"""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_audit as ranks
import verify_decision as verify
from verify_decision import GPU2, ROOT, HERE, INDEX, check, digest, match, read

ARMS = ("B0", "E0", "S1A", "S1S")
SLOTS = {"S1A": 4, "S1S": 1}
ADAPTERS = ["adapter_q_A", "adapter_q_B", "adapter_v_A", "adapter_v_B"]
EXTRA = 819200
K = [1, 2, 3, 4]
INTERVENTIONS = {"S1A": ["repeat", "off", "first", "last", "swap23", "reverse", "drop1", "drop2", "drop3", "mean"], "S1S": ["repeat", "off"]}


def reference(source, arm, seed, ids, gold, shared):
    """Reuse the decision audit without assuming a prior report exists for this seed."""
    folder = source / arm / f"s{seed}"
    c, t, e = [read(folder / name) for name in ("config.json", "train.json", "eval_dev.json")]
    protocol = dict(environment=ranks.report._environment(c["environment"]), precision=c["precision"],
                    micro_scale=c["hyperparameters"]["micro_scale"])
    facts = dict(model=c["model_sha256"], manifest=c["data"]["manifest"])
    check(c["deterministic"] and protocol == shared.setdefault("protocol", protocol), "B0/E0 protocol")
    if "validation" not in shared:
        shared["validation"] = facts
        verify.validate_inputs(shared)
    # audit_cell streams the actual checkpoint and checks the recorded hashes.
    hashes = {"config.json": t["config_sha256"], "best.pt": t["checkpoint_sha256"]}
    hashes.update({f: digest(folder / f) for f in ("train.json", "dev.npz", "eval_dev.json")})
    resource = dict(run_id=source.name, arm=arm, seed=seed, deterministic=True, params=c["params"],
                    new_params=0, hyperparameters=c["hyperparameters"], source_sha256=c["source_sha256"],
                    sha256=hashes, chosen=t["chosen"], train_tokens=t["train_tokens"],
                    layer_tokens=t["layer_tokens"], train_seconds=t["total_seconds"], train_peak_gib=t["peak_gib"],
                    eval_gpu=e["environment"]["visible_devices_env"], eval_peak_gib=e["peak_gib"], latency=e["latency"])
    scores, hist = verify.audit_cell(source, shared, arm, seed, resource, ids, gold, shared)
    match(c, mode="causal", new_param_names=[], trainable_tensors=310)
    resource["budget_hist"] = [r["budget_hist"] for r in hist]
    resource["layer_tokens_each"] = [r["layer_tokens"] for r in hist]
    return resource, {str(k): v for k, v in scores.items()}


def exposure(hist):
    """A K=k forward contributes to each of the first k rounds."""
    return np.cumsum(hist[:0:-1])[::-1].tolist()


def adapter_stats(arm, t, single, loop):
    slots = SLOTS[arm]
    macs = 10 * ((2048 + 1024) + (1024 + 1024)) * (16 // slots)
    exposures = [exposure(h) for h in loop["budget_hist"]]
    for row, counts, cost in zip(t["history"], exposures, loop["layer_tokens_each"], strict=True):
        match(row, round_exposures=counts, layer_tokens=cost)
    match(t, round_exposures=np.sum(exposures, axis=0).tolist(), adapter_macs_per_token_round=macs)
    for field in ("slot_grad_max", "slot_delta_max"):
        check(set(t[field]) == set(ADAPTERS), field)
        for name in ADAPTERS:
            values = np.asarray(t[field][name])
            check(values.shape == (slots,) and np.isfinite(values).all() and (values > 0).all(), f"{field}.{name}")
        summary = "new_param_grads" if field == "slot_grad_max" else "new_param_delta"
        match(t[summary], **{k: max(v) for k, v in t[field].items()})
    norms = [r["slot_correction_norm"] for r in t["history"]]
    norm = np.asarray(norms)
    check(norm.shape == (3, slots) and np.isfinite(norm).all() and (norm > 0).all(), "Invalid ΔW norm")
    projections = [r["slot_projection_norm"] for r in t["history"]]
    for by_proj, combined in zip(projections, norm):
        check(set(by_proj) == {"q", "v"}, "Missing Q/V")
        vectors = np.asarray([by_proj["q"], by_proj["v"]])
        check(vectors.shape == (2, slots) and (vectors > 0).all() and
              np.allclose(np.hypot(*vectors), combined, rtol=2e-6, atol=0), "Inconsistent Q/V norms")
    match(t, slot_correction_norm=norms[-1], slot_projection_norm=projections[-1])
    # B0 sees the same padded batches. Remove prefix/suffix cost from E0's
    # layer-token count to isolate the projections receiving a low-rank update.
    padded, rem = divmod(single["layer_tokens"], 28)
    active, tail = divmod(t["layer_tokens"] - 18 * padded, 10)
    check(not rem and not tail and padded <= active <= 4*padded, "Invalid layer token accounting")
    return dict(chosen_norm=norms[t["chosen"]-1], chosen_projection_norm=projections[t["chosen"]-1],
                slot_projection_norm=projections[-1], round_exposures=t["round_exposures"],
                exposures_each=exposures, slot_grad_max=t["slot_grad_max"],
                slot_delta_max=t["slot_delta_max"], slot_correction_norm=t["slot_correction_norm"],
                adapter_macs_per_token_round=macs, train_adapter_forward_macs=active*macs)


def outputs(folder, arm, ev, ids, gold):
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        check(np.array_equal(data["ids"], ids) and np.array_equal(data["gold"], gold), "Dev index mismatch")
        logits = data["logits"]
    check(logits.shape == (len(ids), 4, 4) and logits.dtype == np.float32, "Invalid budget/score axes")
    scores = {str(k): verify.score(logits[:, k-1], gold) for k in K}
    variants = INTERVENTIONS[arm]
    match(ev, interventions=variants, repeat_exact=True)
    with np.load(folder / "interventions.npz", allow_pickle=False) as data:
        check(set(data.files) == {"ids", "gold", *variants}, "Unexpected interventions")
        check(np.array_equal(data["ids"], ids) and np.array_equal(data["gold"], gold), "Intervention index mismatch")
        for name in variants:
            z = data[name]
            check(z.shape == (len(ids), 4) and z.dtype == np.float32, f"{name} score shape")
            scores[name] = verify.score(z, gold)
            scores[name]["max_abs_logit_change"] = float(np.abs(z - logits[:, 2]).max())
        check(np.array_equal(data["repeat"], logits[:, 2]), "K3 repeat differs")
    return scores


def specialized(root, arm, seed, ids, gold, shared, single, loop):
    folder = root / arm / f"s{seed}"
    c, t, ev = [read(folder / f) for f in ("config.json", "train.json", "eval_dev.json")]
    hashes = {name: digest(folder / name) for name in
              ("config.json", "train.json", "best.pt", "eval_dev.json", "dev.npz", "interventions.npz")}
    protocol = shared["protocol"]
    spec = dict(verify.strategy("E0"), rank=16//SLOTS[arm], slots=SLOTS[arm], adapter_scale=1.)
    hp = dict(loop["hyperparameters"], adapter_lr=1e-4)
    src = loop["source_sha256"].copy()
    for name in ("specialize.py", "specialize_train.py"):
        src[str((HERE / name).relative_to(verify.REPO))] = digest(HERE / name)
    common = dict(run_id=root.name, arm=arm, seed=seed, deterministic=True, head="letter",
                  params=596049920+EXTRA, new_params=EXTRA)
    for obj in (c, t, ev):
        match(obj, **common)
        check(not obj.get("smoke") and not obj.get("short") and obj.get("split", "dev") == "dev", "Non-dev run")
    for obj in (c, t):
        match(obj, smoke=False, short=False, gate_path="P0", base_params=596049920)
    for obj in (c, ev):
        match(obj, budgets=K, tree=None, source_sha256=src, model_sha256=shared["validation"]["model"],
              precision=dict(protocol["precision"], adapter="float32"))
        check(ranks.report._environment(obj["environment"]) == protocol["environment"], "Environment mismatch")
    for obj in (t, ev):
        match(obj, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"])
    match(c, **spec, arm_spec=spec, mode="causal", tied_embeddings=True, trainable_tensors=314,
          inactive_policy="stacked_zero_grad_adamw", new_param_names=ADAPTERS, hyperparameters=hp)
    match(c["data"], train=12126, dev=len(ids), train_tokens=loop["train_tokens"], manifest=shared["validation"]["manifest"])
    match(t, updates=801, selection_k=3, micro_scale=protocol["micro_scale"], train_tokens=loop["train_tokens"])
    check(t["device"] in ("cuda", "cuda:0"), "Invalid device")
    match(ev["environment"], visible_devices_env=GPU2)
    match(ev, split="dev", n=len(ids), device=t["device"], eval_index_sha256=digest(INDEX),
          dev_sha256=hashes["dev.npz"], train_sha256=hashes["train.json"],
          interventions_sha256=hashes["interventions.npz"],
          validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=K))
    latency = ev["latency"]
    check(set(latency) == set(map(str, K)), "Missing timing")
    for timing in latency.values():
        check(timing["batch_count"] == 36 and 0 < timing["peak_gib"] <= ev["peak_gib"]
              and timing["seconds"] > 0 and abs(timing["seconds"]*1000/len(ids)-timing["ms_per_sample"]) < .0001,
              "Inconsistent latency")
    match(ev, peak_gib=max(m["peak_gib"] for m in latency.values()))
    check(all(r["seconds"] > 0 and r["peak"] > 0 for r in t["history"]) and
          abs(t["total_seconds"] - sum(row["seconds"] for row in t["history"])) < .0021, "Training time")
    scores = outputs(folder, arm, ev, ids, gold)
    verify.check_history(t, spec, seed, scores["3"], len(ids))
    selected = t["history"][t["chosen"]-1]
    for key in ("slot_projection_norm", "slot_correction_norm"):
        match(ev, **{key: selected[key]})
    resource = dict(**common, spec=spec, sha256=hashes, source_sha256=src, hyperparameters=hp, chosen=t["chosen"],
                    train_tokens=t["train_tokens"], layer_tokens=t["layer_tokens"], train_seconds=t["total_seconds"],
                    train_peak_gib=t["peak_gib"], eval_peak_gib=ev["peak_gib"], latency=latency, eval_gpu=GPU2,
                    budget_hist=[row["budget_hist"] for row in t["history"]],
                    **adapter_stats(arm, t, single, loop))
    return resource, scores


def contrasts():
    yield "S1A@K3", "S1S@K3"
    for arm in SLOTS:
        for ref in ("E0@K3", "B0@K1", f"{arm}@K1"):
            yield f"{arm}@K3", ref
    yield "E0@K3", "E0@K1"
    yield "E0@K3", "B0@K1"
    for arm, variants in INTERVENTIONS.items():
        for v in variants:
            yield f"{arm}@K3/{v}", f"{arm}@K3"


def label(arm, key):
    return f"{arm}@K{key}" if key.isdigit() else f"{arm}@K3/{key}"


def summarize(scores, resources, gold, groups):
    metrics, pred, paired = {}, {}, {}
    for arm in ARMS:
        for key in scores[arm][0]:
            name = label(arm, key)
            values = [item[key] for item in scores[arm]]
            pred[name] = np.stack([v["pred"] for v in values])
            ranks = np.stack([v["rank"] for v in values])
            m = dict(correct_each=(ranks == 1).sum(1).tolist(), pct=float((ranks == 1).mean()*100),
                     top2_pct=float((ranks <= 2).mean()*100), nll=float(np.mean([v["nll"] for v in values])),
                     brier=float(np.mean([v["brier"] for v in values])))
            if key.isdigit():
                m["ms_per_sample"] = float(np.mean([r["latency"][key]["ms_per_sample"] for r in resources[arm]]))
            else:
                m["max_abs_logit_change"] = [v["max_abs_logit_change"] for v in values]
            metrics[name] = m
    for a, b in contrasts():
        comparison = verify.compare(pred[a], pred[b], gold, groups)
        for key in ("nll", "brier", "top2_pct"):
            comparison["delta_" + key] = metrics[a][key] - metrics[b][key]
        paired[f"{a} - {b}"] = comparison
    return metrics, paired


def render(s):
    lines = [f"# 轮次专属与共享低秩分支 · {s['run_id']}", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组。各列按种子 {' / '.join(map(str, s['seeds']))} 排列。"
             f"B0 和 E0 取自 {s['source_run']}。所有单元均核对输入与源码摘要、预算序列、选轮和独立评测，"
             "计时均使用物理卡 2。单遍按 K1、循环按 K3 的开发集正确数选轮，同分先取较低 NLL 再取较早轮次。", "",
             "主比较为 S1A − S1S，固定 K3、训练预算和总参数量。中间十层的 Q、V 投影各加低秩分支，"
             "S1A 按轮使用四个秩 4 分支，S1S 每轮使用同一个秩 16 分支。两组均新增 819,200 个参数，"
             "有效秩和乘加量不同。主干峰值学习率 1e-5，分支 1e-4，主干 BF16，分支 FP32。"
             f"每次训练 801 次优化更新，微批比例 {s['protocol']['micro_scale']}。", ""]

    def table(title, header, rows):
        lines.extend(["## " + title, "", "| " + " | ".join(header.split()) + " |",
                      "|" + "---|" * len(header.split())])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    def display(xs):
        return " / ".join(map(str, xs))

    normal, probes = [], []
    for name, m in s["metrics"].items():
        row = [name, display(m["correct_each"]), f"{m['pct']:.4f}", f"{m['top2_pct']:.4f}",
               f"{m['nll']:.6f}", f"{m['brier']:.6f}"]
        if "/" in name:
            probes.append(row + [display(f"{x:.6g}" for x in m["max_abs_logit_change"])])
        else:
            normal.append(row + [f"{m['ms_per_sample']:.4f}"])
    table("逐预算平均表现", "路线 各种子答对数 准确率% Top2% NLL Brier 毫秒/题", normal)

    def comparisons(intervention):
        for name, m in s["paired"].items():
            if ("/" in name) == intervention:
                yield [name, f"{m['pp']:+.4f}", m["ci95"], display(m["each"]), display(m["fixed"]),
                       display(m["spoiled"]), display(m["changed_each"]), m["answer_change_rate"],
                       f"{m['delta_nll']:+.6f}", f"{m['delta_brier']:+.6f}"]

    header = "比较 均差pp 95%区间 各种子差pp 改对 改错 换答 换答率% ΔNLL ΔBrier"
    table("模型与预算的配对比较", header, comparisons(False))
    lines.extend(["差值均为左侧减右侧。改对、改错、换答按种子分别列出。换答包含两次都错但预测内容变化。"
                  "先逐题平均种子差值，再按题干组有放回抽样 10,000 次（种子 62194），取 95% 百分位区间。"
                  "区间只反映题干抽样，未校正多重比较，单种子结果只作筛选。", ""])
    table("同一检查点的 K3 干预", "路线 各种子答对数 准确率% Top2% NLL Brier 最大分数差", probes)
    lines.extend(["repeat 重复原始前向并要求四项分数逐值一致。off 关闭分支。"
                  "first、last 将第 1、3 轮分支分别用于全部三轮，swap23 交换第 2、3 轮，reverse 反转三个分支。"
                  "drop1、drop2、drop3 只关闭对应轮，mean 各轮均使用三轮有效权重增量 BA 的平均值。"
                  "最大分数差为相对原始 K3 的最大绝对 logit 差。下表改对和改错均指干预后相对原始状态的变化，"
                  "正准确率差表示干预后改善。", ""])
    table("干预减原始 K3", header, comparisons(True))
    costs, exposures, slots = [], [], []
    for arm, resources in s["resources"].items():
        for r in resources:
            prefix = [arm, r["seed"]]
            costs.append(prefix + [r["chosen"], r["params"], r["new_params"], r["layer_tokens"],
                                   r["train_seconds"], r["train_peak_gib"], r["eval_peak_gib"],
                                   r.get("adapter_macs_per_token_round", 0), r.get("train_adapter_forward_macs", 0)])
            if arm == "B0":
                continue
            counts = np.sum([exposure(h) for h in r["budget_hist"]], axis=0)
            exposures.append(prefix + [*counts])
            for i in range(SLOTS.get(arm, 0)):
                for proj in ("q", "v"):
                    fields = [f"{r[key][f'adapter_{proj}_{part}'][i]:.6g}"
                              for key in ("slot_grad_max", "slot_delta_max") for part in ("A", "B")]
                    norms = [f"{r[key][proj][i]:.6g}" for key in ("chosen_projection_norm", "slot_projection_norm")]
                    slots.append(prefix + [i+1, proj.upper(), *fields, *norms])
    table("训练和评测成本", "组 种子 选中轮 参数 新增参数 训练层token 训练秒 训练峰值GiB 评测峰值GiB 每token每轮新增MAC 训练前向新增MAC", costs)
    lines.extend(["层 token 包含右填充。从 B0 总层 token 除以 28 得含填充 token 数，循环路线扣除 18 个固定层后，"
                  "每层每 token 按秩 × [(2048 + 1024) + (1024 + 1024)] 计算额外乘加。仅计训练前向的低秩矩阵乘法，不含反向、优化器及评测。", ""])
    table("各轮实际参与的优化更新次数", "组 种子 第1轮 第2轮 第3轮 第4轮", exposures)
    table("分支学习情况", "组 种子 分支 投影 A梯度 B梯度 A变化 B变化 选中轮ΔW范数 末轮ΔW范数", slots)
    lines.extend(["梯度是裁剪前最大绝对值，变化是训练结束相对初始化的最大绝对参数差，ΔW 为十层合计 Frobenius 范数。"
                  "S1S 的唯一分支由所有轮共享。S1A 未参与当前预算的分支没有任务梯度，AdamW 动量与权重衰减仍可能更新它。", ""])
    return "\n".join(lines)


def build(run_id, source_run, seeds, output_dir, base=ROOT):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    check(run_id != source_run and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", r)
                                       for r in (run_id, source_run)), "Invalid run IDs")
    check(seeds and len(set(seeds)) == len(seeds) and min(seeds) >= 0, "Invalid seeds")
    rows = ranks.report.index_rows("dev")
    ids = [row["example_id"] for row in rows]
    check(len(set(ids)) == len(rows) == 1562, "Incomplete dev")
    gold = np.array([row["answer"] for row in rows])
    groups = np.array([row["stem_group"] for row in rows])
    shared = {}
    scores, resources = ({a: [] for a in ARMS} for _ in range(2))
    for seed in seeds:
        for arm in ARMS:
            try:
                if arm in SLOTS:
                    r, result = specialized(base / run_id, arm, seed, ids, gold, shared,
                                            resources["B0"][-1], resources["E0"][-1])
                else:
                    r, result = reference(base / source_run, arm, seed, ids, gold, shared)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{arm} s{seed} {exc}") from exc
            scores[arm].append(result)
            resources[arm].append(r)
    metrics, paired = summarize(scores, resources, gold, groups)
    summary = dict(run_id=run_id, source_run=source_run, seeds=seeds, arms=list(ARMS), split="dev", n=len(rows),
                   stems=len(np.unique(groups)), protocol=shared["protocol"], validation=shared["validation"],
                   report_sha256=digest(Path(__file__)), primary="S1A@K3 - S1S@K3",
                   resources=resources, metrics=metrics, paired=paired)
    markdown = render(summary)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow("split id seed arm K intervention gold pred correct gold_rank".split())
        for arm in ARMS:
            for seed, items in zip(seeds, scores[arm]):
                for key, item in items.items():
                    k, variant = (key, "normal") if key.isdigit() else ("3", key)
                    for idx, y, pred, rank in zip(ids, gold, item["pred"], item["rank"], strict=True):
                        writer.writerow(["dev", idx, seed, arm, k, variant, "ABCD"[y], "ABCD"[pred],
                                         int(rank == 1), rank])
    with (out / "report.md").open("x", encoding="utf8") as fp:
        fp.write(markdown)
    ranks.write(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="s1pilot01")
    parser.add_argument("--source-run", default="decision01")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = build(**vars(args))
    print(args.output_dir / "report.md", summary["primary"], summary["paired"][summary["primary"]])
