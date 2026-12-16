"""CPU-only P0/R0.1 audit of archived dev predictions. No model imports or writes to inputs."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attention_report as report

RUNS = ("pilot01", "gatepilot01")
ARMS = ("B0", "E0", "E3", "E5", "E7")
ROOT = report.ATT_DIR
sha = report._file_sha256


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, obj):
    with path.open("x", encoding="utf8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2, allow_nan=False)


def rank_scores(logits, gold):
    """Rows correspond to questions, last axis to A–D. Stable ties follow argmax."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(gold)
    require(z.shape == (len(y), 4) and np.isfinite(z).all() and np.isin(y, range(4)).all(),
            "Invalid logits or labels")
    i = np.arange(len(y))
    order = np.argsort(-z, axis=1, kind="stable")
    pred, second = order[:, 0], order[:, 1]
    rank = 1 + np.argmax(order == y[:, None], axis=1)
    sorted_z = z[i[:, None], order]
    gap = sorted_z[:, 0] - sorted_z[:, 1]
    gold_gap = z[i, y] - z[i, np.where(pred == y, second, pred)]
    logp = z - z.max(1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(1, keepdims=True))
    probs = np.exp(logp)
    return dict(pred=pred, rank=rank, margin=gap, gold_gap=gold_gap,
                tie=(np.diff(sorted_z, axis=1) == 0).any(1), top_tie=gap == 0,
                confidence=probs[i, pred], gold_p=probs[i, y], nll=-logp[i, y],
                brier=((probs - np.eye(4)[y]) ** 2).sum(1))


def stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def mean(x):
    return float(x.mean()) if x.size else None


def metrics(scores):
    rank, conf = scores["rank"], scores["confidence"]
    hit = rank == 1
    bins = np.minimum((conf * 10).astype(int), 9)
    calibration = []
    ece = 0.
    for i in range(10):
        mask = bins == i
        if mask.any():
            calibration.append(dict(bin=i, n=int(mask.sum()), accuracy=mean(hit[mask]), confidence=mean(conf[mask])))
            ece += abs(float((conf[mask] - hit[mask]).sum())) / hit.size
    counts = np.bincount(rank.ravel(), minlength=5)[1:]
    return dict(n=rank.size, rank_counts=counts.tolist(), top1=mean(hit), top2=mean(rank <= 2),
                top3=mean(rank <= 3), mrr=mean(1 / rank), mean_rank=mean(rank),
                ties=int(scores["tie"].sum()), top_ties=int(scores["top_tie"].sum()),
                rank2_given_error=mean(rank[~hit] == 2), wrong_confidence=mean(conf[~hit]),
                wrong_at_least_90=int(((conf >= .9) & ~hit).sum()), ece10=ece, calibration=calibration,
                **{k: mean(scores[k]) for k in ("margin", "gold_gap", "gold_p", "confidence", "nll", "brier")})


def transitions(before, after):
    """Each row of a stacked input is a seed on the same indexed questions."""
    a, b = before["rank"], after["rank"]
    require(a.shape == b.shape, "Pairing mismatch")
    fixed, spoiled = (a > 1) & (b == 1), (a == 1) & (b > 1)
    wrong = (a > 1) & (b > 1)
    same = before["pred"] == after["pred"]
    delta_p = after["gold_p"] - before["gold_p"]
    table = np.bincount(((a - 1) * 4 + b - 1).ravel(), minlength=16).reshape(4, 4)
    return dict(n=a.size, matrix=table.tolist(), fixed=int(fixed.sum()), spoiled=int(spoiled.sum()),
                fixed_from2=int(table[1, 0]), spoiled_to2=int(table[0, 1]), changed=int((~same).sum()),
                unique_fixed=int(np.atleast_2d(fixed).any(0).sum()),
                unique_spoiled=int(np.atleast_2d(spoiled).any(0).sum()),
                wrong_both=int(wrong.sum()), same_wrong=int((wrong & same).sum()),
                same_wrong_stronger=int((wrong & same & (after["confidence"] > before["confidence"])).sum()),
                rank_better=int((b < a).sum()), rank_worse=int((b > a).sum()),
                gold_p_up=int((delta_p > 0).sum()), mean_gold_p_delta=mean(delta_p),
                fixed_gold_p_delta=mean(delta_p[fixed]), spoiled_gold_p_delta=mean(delta_p[spoiled]),
                unchanged_answer_gold_p_delta=mean(delta_p[same]),
                delta_pp=100 * mean((b == 1).astype(float) - (a == 1)),
                **{f"delta_{k}": mean(after[k] - before[k]) for k in ("gold_gap", "nll", "brier")})


def paired(before, after, groups):
    result = transitions(before, after)
    result["bootstrap"] = report.paired_compare(after["rank"] == 1, before["rank"] == 1, groups,
                                                 after["pred"], before["pred"])
    return result


def b0_log(run, seed, train):
    pattern = "B0.train.log" if run == RUNS[0] and seed == 42 else f"B0.s{seed}.train.gpu*.log"
    paths = list((ROOT / run / "logs").rglob(pattern))
    require(len(paths) == 1, f"Ambiguous log {paths}")
    path, = paths
    text = path.read_text("utf8")
    require(f"DONE B0 {seed} chosen {train['chosen']} " in text, str(path))
    steps = re.findall(r"(?m)^1 (0|9) 1 loss ([\d.]+) grad ([\d.]+) ", text)
    require([i for i, _, _ in steps] == ["0", "9"], str(path))
    return dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
                physical_gpu=int(re.search(r"Using physical GPU (\d+)", text)[1]),
                steps={str(int(i)+1): dict(loss=float(v), grad=float(g)) for i, v, g in steps})


def cell(run, arm, seed, rows, index_hash, out):
    folder = ROOT / run / arm / f"s{seed}"
    c, t, e = [read(folder / name) for name in ("config.json", "train.json", "eval_dev.json")]
    budgets = report.ARM_BUDGETS[arm]
    k = 1 if arm == "B0" else 3
    for doc in (c, t, e):
        require((doc["run_id"], doc["arm"], doc["seed"]) == (run, arm, seed) and
                not doc.get("smoke") and not doc.get("short"), str(folder))
    require(c["budgets"] == e["budgets"] == budgets and e["split"] == "dev" and e["n"] == len(rows)
            and c["data"]["manifest"]["eval_index_sha256"] == e["eval_index_sha256"] == index_hash
            and c["selection_budget"] == t["selection_k"] == k and t["updates"] == 801, str(folder))
    hist = t["history"]
    require([r["epoch"] for r in hist] == [1, 2, 3] and
            max(hist, key=lambda r: (r["dev"]["correct"], -r["dev"]["nll"]))["epoch"] == t["chosen"],
            f"Selection mismatch {folder}")
    hashes = {f: sha(folder / f) for f in ("config.json", "train.json", "eval_dev.json", "dev.npz", "best.pt")}
    require(hashes["best.pt"] == e["checkpoint_sha256"], f"Checkpoint mismatch {folder}")
    if run == RUNS[1]:
        require(t["checkpoint_sha256"] == hashes["best.pt"] and
                t["config_sha256"] == e["config_sha256"] == hashes["config.json"] and
                e["gate_path"] == c["gate_path"] == t["gate_path"] and
                all(c[key] == e[key] for key in ("precision", "source_sha256", "model_sha256")), str(folder))
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        z, y, ids = data["logits"], data["gold"], data["ids"]
    report.validate_score_arrays(ids, y, z, rows, budgets, arm)
    scores = {b: rank_scores(z[:, j], y) for j, b in enumerate(budgets)}
    values = {b: metrics(s) for b, s in scores.items()}
    chosen = hist[t["chosen"] - 1]["dev"]
    require(chosen["correct"] == values[k]["rank_counts"][0] and all(
        math.isclose(values[k][m], chosen[m], abs_tol=2.1e-6) for m in ("nll", "brier")), str(folder))
    obj = dict(run_id=run, arm=arm, seed=seed, sha256=hashes, gate_path=c.get("gate_path", "legacy"),
               chosen=t["chosen"], history=hist, metrics=values, train_seconds=t["total_seconds"],
               train_peak_gib=t["peak_gib"], latency=e["latency"], params=c["params"])
    if k == 3:
        obj["k1_to_k3"] = transitions(scores[1], scores[3])
    else:
        require(c.get("gate_path", "P0") == "P0" and c["single"] and not c["use_gate"] and
                all(r["budget_hist"] == [0, 267, 0, 0, 0] for r in hist), str(folder))
        obj.update(config=c, evaluation=e, log=b0_log(run, seed, t))
    target = out / run / arm / f"s{seed}"
    target.mkdir(parents=True)
    write(target / "metrics.json", obj)
    with (target / "questions.csv").open("x", newline="", encoding="utf8") as fp:
        w = csv.writer(fp)
        w.writerow(["id", "stem_group", "gold", "k", *scores[1]])
        for b, s in scores.items():
            for row, fields in zip(rows, zip(*s.values())):
                w.writerow([row["example_id"], row["stem_group"], row["answer"], b, *fields])
    return obj, scores


def audit_b0(metadata, scores, groups):
    a, b = RUNS
    seeds = (42, 43, 44)
    old, new = [[metadata[run, "B0", seed] for seed in seeds] for run in RUNS]
    cfg = [o["config"] for o in old + new]
    # Only hash the train/dev texts that are in scope for this audit.
    input_hashes = {f"{s}_zh.txt": sha(report.HERE.parent / "data" / f"{s}_zh.txt") for s in ("train", "dev")}
    for c in cfg:
        for record in c["data"]["manifest"]["files"]:
            if record["file"] in input_hashes:
                require(input_hashes[record["file"]] == record["actual_sha256"] == record["expected_sha256"],
                        "Input file mismatch")
    models = {f["Path"]: f["Sha256"] for f in read(report.HERE.parent / "repo.json")["Data"]["Files"]}
    require(all(c["model_sha256"] == models for c in cfg[3:]), "Base model mismatch")
    keys = ("data", "hyperparameters", "arm_spec", "params", "selection_budget", "budgets")
    require(all(all(c[key] == cfg[0][key] for key in keys) for c in cfg), "B0 protocol changed")
    envs = [c["environment"] for c in cfg] + [obj["evaluation"]["environment"] for obj in old + new]
    env_keys = ("platform", "python", "torch", "numpy", "transformers", "torch_cuda", "gpu", "device")
    require(all(all(e[k] == envs[0][k] for k in env_keys) for e in envs), "B0 environment changed")
    dev_devices = {obj["evaluation"]["environment"]["visible_devices_env"] for obj in old + new}
    require(len(dev_devices) == 1 and all(obj["latency"]["1"]["batch_count"] == 36 for obj in old + new),
            "Different B0 evaluation setup")
    first, second = [stack([scores[r, "B0", s][1] for s in seeds]) for r in (a, b)]
    paired_result = paired(first, second, groups)
    final = [sum(o["history"][2]["dev"]["correct"] for o in batch) for batch in (old, new)]
    selected = [sum(o["metrics"][1]["rank_counts"][0] for o in batch) for batch in (old, new)]
    return dict(paired=paired_result, selected=selected, final_epoch=final,
                selected_minus_final=[s-f for s, f in zip(selected, final)], input_sha256=input_hashes,
                evaluation_gpu=next(iter(dev_devices)), shared_config={k: cfg[0][k] for k in keys},
                shared_environment={k: envs[0][k] for k in env_keys},
                by_seed={s: transitions(scores[a, "B0", s][1], scores[b, "B0", s][1]) for s in seeds})


def summarize(scores, groups):
    results = {}
    for run in RUNS:
        results[run] = {}
        for arm in ARMS:
            seeds = sorted(s for r, a, s in scores if (r, a) == (run, arm))
            if not seeds:
                continue
            by_k = {k: stack([scores[run, arm, s][k] for s in seeds]) for k in report.ARM_BUDGETS[arm]}
            obj = dict(seeds=seeds, metrics={k: metrics(v) for k, v in by_k.items()})
            if arm != "B0":
                baseline = stack([scores[run, "B0", s][1] for s in seeds])
                obj.update(k1_to_k3=paired(by_k[1], by_k[3], groups),
                           b0_to_k3=paired(baseline, by_k[3], groups))
            results[run][arm] = obj
    return results


def markdown(summary, metadata):
    a = summary["b0"]
    p = a["paired"]
    s = summary["groups"]
    def diff(t):
        lo, hi = t["bootstrap"]["ci95"]
        return f"{t['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    def table(header, rows):
        lines.append("| " + " | ".join(header.split()) + " |")
        lines.append("|" + "---|" * len(header.split()))
        lines.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
        lines.append("")

    def fraction(x, n):
        return f"{x}/{n} ({100*x/n:.1f}%)" if n else "—"

    lines = ["# B0 复核与正确答案排名 · rank01", "",
             "读取两批已存 dev.npz，未推理或训练。箭头均从左到右，差值为后者减前者。"
             "旧批为 pilot01，新批为 gatepilot01。", "",
             "## P0　同种子、同题核对 B0", "",
             f"旧批 {a['selected'][0]}/4686（{a['selected'][0]/46.86:.4f}%），"
             f"新批 {a['selected'][1]}/4686（{a['selected'][1]/46.86:.4f}%）。"
             f"实际差 **{diff(p)} pp**，未对显示后的百分比做减法。"
             f"换答 {p['changed']} 次，改对 {p['fixed']}，改错 {p['spoiled']}，"
             f"NLL {p['delta_nll']:+.4f}，Brier {p['delta_brier']:+.4f}。区间包含零。", ""]
    rows, logs = [], []
    for seed, result in a["by_seed"].items():
        for run in RUNS:
            o = metadata[run, "B0", seed]
            h = o["history"]
            log = o["log"]
            rows.append([seed, run, *[r["dev"]["correct"] for r in h], o["chosen"],
                         f"{o['metrics'][1]['top1']*100:.3f}", f"{o['metrics'][1]['nll']:.4f}",
                         f"{o['metrics'][1]['brier']:.4f}", o["latency"]["1"]["ms_per_sample"]])
            logs.append([seed, run, log["physical_gpu"], *[v for step in log["steps"].values() for v in step.values()]])
    table("种子 批次 第1轮答对 第2轮答对 第3轮答对 选中轮 准确率% NLL Brier 毫秒/题", rows)
    table("种子 新−旧(pp) 换答 改对 改错 正解升名次 正解降名次",
          [[seed, f"{t['delta_pp']:+.4f}", t["changed"], t["fixed"], t["spoiled"],
            t["rank_better"], t["rank_worse"]] for seed, t in a["by_seed"].items()])
    lines.extend([f"若两批都用第三轮日志，正确数为 {a['final_epoch'][0]} → {a['final_epoch'][1]}，"
                  f"差 {a['final_epoch'][1]-a['final_epoch'][0]:+d}。按既定规则先最大化答对数，再最小化 NLL，"
                  f"同分取较早轮。旧批比固定第三轮多 {a['selected_minus_final'][0]}，新批多 {a['selected_minus_final'][1]}。"
                  "这是已记录分数的算术拆分，选轮本身依赖训练轨迹。", ""])
    table("种子 批次 训练卡 首批损失 首批梯度范数 前10批累计均损失 第10批梯度范数", logs)
    env = a["shared_environment"]
    lines.extend(["首批损失在日志精度下相同，裁剪前梯度范数已有差别。第 10 次更新记录的累计均损失也不同。"
                  "43、44 两次各用同一物理卡，仍出现分歧。差异早于选轮和独立评测。", "",
                  f"- 两批训练与开发数据清单一致，核验本地 train/dev 原文 SHA-256、开发集索引、所有题号顺序和标签。"
                  f"固定 {summary['n']} 题、{summary['stems']} 个题干组。六个 B0 的 best.pt 与独立评测哈希一致，"
                  "在同一卡上各 36 批。用独立 logits 重算的正确数、NLL 和 Brier 与选中轮匹配，容许浮点舍入。",
                  "- 两批 B0 都是单遍因果 K1、596,049,920 参数，BF16，训练 12,126 题，"
                  "2,492,412 token。3 × 267 次更新，微批比例 1，AdamW 峰值 1e-5，CE + 0.5 Brier。"
                  "配置一致不能证明实际逐批顺序、内核或中间张量完全相同。",
                  f"- 一致的环境包括 {env['gpu']['name']}、PyTorch {env['torch']}、Transformers {env['transformers']}。"
                  "两批均记录工作区有未提交修改。新批显式记录 P0，矩阵乘法 TF32 关闭，并保存基座与训练源码哈希。"
                  "旧批只记录 BF16 和无门控，未保存等价的逐文件源码、基座哈希与 TF32 开关。"
                  "新批归档脚本补丁包含梯度非有限检查、损失标量读取时机及批次生成代码变化，不能据此还原旧批实际工作区。",
                  "- 所以目前能定位到训练早期已有可观测分歧，无法将其唯一归因于代码、硬件、算子非确定性或随机性。"
                  "后续只对同批、同种子、同协议基线计算增益。", "",
                  "## R0.1　按组和预算汇总", "",
                  "每个种子都对同一份开发集独立作答。表中每个种子与题号的组合计一个题次，"
                  "单种子 1,562，多种子 4,686。跨组和跨批次不重复合并成一份独立样本。"
                  "K1、K3 是同一权重不同预算的完整前向，阻尼不同，不能解读为同一轨迹的第一、三轮。"
                  "按 logits 降序排列，完全同分按 A、B、C、D 顺序，和 argmax 一致。"
                  "分差取第一名减第二名，正解差取正确项减最高错误项，均为原始 logit 均值。", ""])
    ranks, calibration, changes, errors, paired_rows = [], [], [], [], []
    for run, groups in s.items():
        for arm, group in groups.items():
            tag = f"{run}/{arm}"
            seeds = ",".join(map(str, group["seeds"]))
            for k, m in group["metrics"].items():
                ranks.append([tag, seeds, k, *[f"{100*m[key]:.2f}" for key in ("top1", "top2", "top3")],
                              *[f"{m[key]:.4f}" for key in ("mrr", "mean_rank", "margin", "gold_gap")],
                              f"{m['ties']}/{m['top_ties']}"])
                calibration.append([tag, k, *[f"{m[key]:.4f}" for key in ("gold_p", "confidence", "nll", "brier")],
                                    f"{100*m['ece10']:.2f}", f"{100*m['rank2_given_error']:.2f}",
                                    m["wrong_at_least_90"], m["n"] - m["rank_counts"][0]])
            if arm == "B0":
                continue
            t = group["k1_to_k3"]
            changes.append([tag, fraction(t["fixed_from2"], t["fixed"]), fraction(t["spoiled_to2"], t["spoiled"]),
                            t["unique_fixed"], t["unique_spoiled"], t["changed"], diff(t)])
            errors.append([tag, t["wrong_both"], t["same_wrong"], t["same_wrong_stronger"], t["gold_p_up"],
                           *[f"{t[key]:+.4f}" for key in ("mean_gold_p_delta", "delta_nll", "delta_brier")]])
            b = group["b0_to_k3"]
            paired_rows.append([tag, seeds, diff(b), b["fixed"], b["spoiled"], f"{b['delta_nll']:+.4f}",
                                f"{b['delta_brier']:+.4f}"])
    table("批次/组 种子 K Top1% Top2% Top3% MRR 平均排名 分差 正解差 任意同分/第一同分", ranks)
    lines.extend(["### 概率质量与错误集中度", "",
                  "softmax 仅覆盖四个字母。置信度取最大概率，Brier 对四项平方误差求和再平均。"
                  "ECE 使用等宽十箱，左闭右开，末箱含 1，按题次数加权绝对准确率与置信度差。"
                  "第二占比在所有错误中计算，高信错指置信度至少 90% 的错误题次。", ""])
    table("批次/组 K 正解概率 置信度 NLL Brier ECE(pp) 错误中第二% 高信错 总错误", calibration)
    lines.extend(["### K1 → K3 的方向", "",
                  "前两列各自以全部改对或改错题次为分母。去重列按题号跨种子合并，同题可同时出现在两列。", ""])
    table("批次/组 原第二/改对 降到第二/改错 去重改对 去重改错 换答 Δ准确率及95%区间(pp)", changes)
    table("批次/组 仍错 同一错项 其中更自信 正解概率上升 平均Δ正解概率 ΔNLL ΔBrier", errors)
    lines.extend(["### 配对单遍对照 · 同批同种子的 K3 减 B0", "",
                  "所有准确率区间先对相同题号的种子差值求均值，再按题干组配对有放回抽样 10,000 次，"
                  "NumPy 种子 62194，百分位法。区间只反映题干抽样，不覆盖所有训练随机性，也未作多重比较修正。", ""])
    table("批次/组 种子 Δ准确率及95%区间(pp) 改对 改错 ΔNLL ΔBrier", paired_rows)
    lines.extend(["### 解释与复核", "",
                  "原第二名在改对中占比明显高于其在全部 K1 错误中的占比，历史 159/179 的方向再现。"
                  "反向损失也高度集中于头两名。新批 E7 三种子改对和改错相抵，NLL 与 Brier 同时下降。"
                  "概率质量可以因分数变化而改善，即使最终判定没有净收益。"
                  "值得测试提升前两名区分的读出或排序损失，同时保留改错数、校准与同批 B0 对照。"
                  "仅据字母分数无法区分语义理解、条件组合和最终评分的因果作用。", "",
                  "从仓库根运行 `.venv/bin/python -B QwenLogic/LoopLab/attention/rank_audit.py --run-id rank02`，"
                  "替换为未使用的编号。每个批次/路线/s种子下的 metrics.json 含输入哈希和完整指标，"
                  "questions.csv 的 gold 和 pred 取 0–3 表示 A–D。summary.json 保存各组所有预算和四阶排名转移矩阵，"
                  "行是原排名，列是新排名。B0 子目录另含原始配置、训练日志摘要及独立评测信息。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="rank01")
    args = parser.parse_args()
    require(re.fullmatch(r"rank[0-9]+", args.run_id), "Use rank followed by digits")
    out = ROOT / args.run_id
    out.mkdir(exist_ok=False)
    rows = report.index_rows("dev")
    groups = np.array([r["stem_group"] for r in rows])
    require(len(rows) == len(set(r["example_id"] for r in rows)) == 1562, "Invalid dev index")
    index_hash = sha(report.INDEX)
    metadata, scores = {}, {}
    for run in RUNS:
        for arm in ARMS:
            for path in sorted((ROOT / run / arm).glob("s*/dev.npz")):
                key = (run, arm, int(path.parent.name[1:]))
                metadata[key], scores[key] = cell(*key, rows, index_hash, out)
                print(*key, "checked", flush=True)
    summary = dict(run_id=args.run_id, n=len(rows), stems=len(np.unique(groups)), index_sha256=index_hash,
                   script_sha256=sha(Path(__file__)), b0=audit_b0(metadata, scores, groups),
                   groups=summarize(scores, groups))
    write(out / "summary.json", summary)
    with (out / "report.md").open("x", encoding="utf8") as fp:
        fp.write(markdown(summary, metadata))
    print(out / "report.md")


if __name__ == "__main__":
    main()
