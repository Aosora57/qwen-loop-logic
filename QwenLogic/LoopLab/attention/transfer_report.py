"""CPU audit for matched transfer experiments. Requires the J control of one family."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_report as dr
import rank_audit as ranks
import verify_decision as verify
from verify_decision import check, match, digest, read, ROOT, HERE, REPO, GPU2

ARMS = ("S3J", "S3C", "S4J", "S4U", "S4A", "S4B", "S4C")
K = [1, 2, 3, 4]
BASE = 596049920


def strategy(arm):
    budgets = [2, 4] if arm.startswith("S3") else [1, 3]
    return dict(verify.strategy("E0"), joint_budgets=budgets, selection_budget=budgets[-1])


def recipe(arm, scale):
    spec = strategy(arm)
    i, j = spec["joint_budgets"]
    hp = dr.recipe(spec, scale)
    hp.update(aux_weight=.1, threshold=.8, temperature=1., microbatch_token_budget=1800 if i == 2 else 2350,
              budget_sampling=f"independent K{i},K{j}; mean loss")
    return hp


def validate_aux(arm, row):
    a = row["aux"]
    match(a, n=12126)
    check(all(np.isfinite(x) for x in a.values()) and a["base_loss"] > 0, "Invalid auxiliary loss")
    if arm.startswith("S3"):
        match(a, active_fraction=int(arm == "S3C"))
        check(-1e-5 <= a["cosine_distance"] <= 2.00001, "Invalid cosine distance")
        loss = a["active_fraction"] * a["cosine_distance"]
    else:
        first, second = a["eligible_a"], a["eligible_b"]
        check(0 <= first <= 1 and 0 <= second <= 1-first+1e-7, "Invalid eligibility")
        forward = 1 if arm == "S4U" else first if arm in ("S4A", "S4C") else 0
        backward = second if arm in ("S4B", "S4C") else 0
        loss = 0.
        for direction, rate in (("1_to_3", forward), ("3_to_1", backward)):
            raw, masked = a["kl_"+direction], a["masked_kl_"+direction]
            check(abs(a["active_"+direction] - rate) < 1e-7, "Wrong transfer direction or trigger rate")
            check(-1e-6 <= masked <= raw+1e-6, "Invalid masked KL")
            if rate in (0, 1):
                check(abs(masked - rate*raw) < 1e-6, "Invalid fully active or inactive KL")
            loss += masked
    check(abs(a["weighted_aux_loss"] - .1*loss) < 2e-6 and
          abs(row["loss"] - a["base_loss"] - a["weighted_aux_loss"]) < 2e-6, "Loss mismatch")


def load(root, arm, seed, rows, shared):
    path = root / arm / f"s{seed}"
    c, t, ev = [read(path / name) for name in ("config.json", "train.json", "eval_dev.json")]
    hashes = {name: digest(path/name) for name in ("config.json", "train.json", "best.pt", "dev.npz", "eval_dev.json")}
    spec = strategy(arm)
    scale, precision = c["hyperparameters"]["micro_scale"], c["precision"]
    match(precision, gate_path="P0", base="bfloat16", master="float32", autocast="bfloat16",
          projection="bfloat16", multiply="bfloat16", readout="float32", local_tf32=None,
          deterministic=True, delta_projection=None, matmul_tf32=False, cublas_workspace_config=":4096:8")
    protocol = dict(precision=precision, micro_scale=scale, environment=dr.report._environment(c["environment"]))
    check(protocol == shared.setdefault("protocol", protocol), "Training protocol mismatch")
    if "validation" not in shared:
        shared["validation"] = dict(manifest=c["data"]["manifest"], model=c["model_sha256"])
        verify.validate_inputs(shared)
    files = dr.sources(None)
    train_path = HERE / "transfer_train.py"
    files[str(train_path.relative_to(REPO))] = digest(train_path)
    common = dict(arm=arm, run_id=root.name, seed=seed, head="letter", params=BASE, new_params=0, deterministic=True)
    for obj in (c, t, ev):
        match(obj, **common)
        check(not obj.get("short") and not obj.get("smoke") and obj.get("split", "dev") == "dev", "Non-dev run")
    for obj in (c, t):
        match(obj, gate_path="P0", base_params=BASE, smoke=False, short=False)
    for obj in (c, ev):
        match(obj, budgets=K, source_sha256=files, model_sha256=shared["validation"]["model"], tree=None,
              precision=precision)
        check(dr.report._environment(obj["environment"]) == protocol["environment"], "Environment mismatch")
    for obj in (t, ev):
        match(obj, checkpoint_sha256=hashes["best.pt"], config_sha256=hashes["config.json"])
    hp = recipe(arm, scale)
    match(c, **spec, arm_spec=spec, mode="causal", tied_embeddings=True, trainable_tensors=310,
          new_param_names=[], projection_width=None, hyperparameters=hp)
    match(c["data"], train=12126, dev=len(rows), manifest=shared["validation"]["manifest"], train_tokens=2492412)
    match(t, updates=801, selection_k=spec["selection_budget"], train_tokens=2492412, micro_scale=scale,
          new_param_grads={}, new_param_delta={})
    check(t["device"] in ("cuda", "cuda:0"), "Invalid device")
    match(ev["environment"], visible_devices_env=GPU2)
    match(ev, split="dev", n=len(rows), eval_index_sha256=digest(verify.INDEX), device=t["device"],
          dev_sha256=hashes["dev.npz"], train_sha256=hashes["train.json"],
          validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=K))
    latency = ev["latency"]
    check(set(latency) == set(map(str, K)), "Missing budget")
    for m in latency.values():
        check(m["batch_count"] == 36 and m["peak_gib"] > 0 and m["seconds"] > 0 and
              abs(m["seconds"] * 1000 / len(rows) - m["ms_per_sample"]) < .0001, "Invalid latency")
    match(ev, peak_gib=max(m["peak_gib"] for m in latency.values()))
    with np.load(path/"dev.npz", allow_pickle=False) as f:
        ids, gold, z = f["ids"], f["gold"], f["logits"]
    check(gold.dtype.kind in "iu" and z.dtype == np.float32, "Wrong score dtype")
    dr.report.validate_score_arrays(ids, gold, z, rows, K)
    scores = {k: ranks.rank_scores(z[:, k-1], gold) for k in K}
    costs = dr.history(t, scores[t["selection_k"]], spec, seed)
    check(costs == shared.setdefault("layer_tokens_each", costs), "Unmatched layer cost")
    layers = sum(28+10*(k-1) for k in spec["joint_budgets"])
    check(all(cost == 2499425*layers for cost in costs), "Unexpected padded tokens")
    for row in t["history"]:
        validate_aux(arm, row)
        d = row["dev"]
        check(d["n"] == len(rows) and abs(d["pct"]-100*d["correct"]/len(rows)) <= .000101 and
              0 <= d["correct"] <= len(rows) and 0 <= d["nll"] < np.inf and 0 <= d["brier"] <= 2, "Epoch scores")
    return scores, dict(**common, sha256=hashes, source_sha256=files, hyperparameters=hp, chosen=t["chosen"],
                        train_tokens=t["train_tokens"], layer_tokens=t["layer_tokens"], train_peak_gib=t["peak_gib"],
                        train_seconds=t["total_seconds"], eval_gpu=GPU2, latency=latency, eval_peak_gib=ev["peak_gib"],
                        history=t["history"])


def analyze(scores, resources, control, gold, groups):
    shallow, deep = strategy(control)["joint_budgets"]
    metrics, paired, gains, differences = {}, {}, {}, {}
    for arm, values in scores.items():
        metrics[arm] = {}
        for k, v in values.items():
            m = ranks.metrics(v)
            m.update(correct_each=(v["rank"] == 1).sum(1).tolist(), pct=100*m["top1"], top2_pct=100*m["top2"],
                     ms_per_sample=float(np.mean([r["latency"][str(k)]["ms_per_sample"] for r in resources[arm]])))
            metrics[arm][str(k)] = m
        gains[arm] = (values[deep]["rank"] == 1).astype(int) - (values[shallow]["rank"] == 1)
        contrasts = [(deep, arm, shallow)]
        if arm != control:
            contrasts.extend((k, control, k) for k in K)
        for k, other, j in contrasts:
            x, y = values[k], scores[other][j]
            result = verify.compare(x["pred"], y["pred"], gold, groups)
            result.update(copy_pct=float(100*np.mean(x["pred"] == y["pred"])),
                          net_each=((x["rank"] == 1).sum(1)-(y["rank"] == 1).sum(1)).tolist())
            for field in ("nll", "brier", "confidence"):
                result["delta_"+field] = float(np.mean(x[field] - y[field]))
            paired[f"{arm}@K{k} - {other}@K{j}"] = result
    for arm in gains:
        if arm == control:
            continue
        d = gains[arm] - gains[control]
        differences[arm] = dict(net_each=d.sum(1).tolist(), pp=float(100*d.mean()),
                                ci95=verify.intervals(d, groups)[0])
    return metrics, paired, differences


def render(s):
    control = s["control"]
    i, j = strategy(control)["joint_budgets"]
    def show(xs):
        return " / ".join(map(str, xs))

    lines = [f"# 联合预算对照 · {s['run_id']} · {control[:2]}", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组。种子顺序为 {show(s['seeds'])}。"
             f"统一使用 K{i} 和 K{j} 独立前向，监督损失各占一半。按 K{j} 正确数、较低 NLL、较早轮次选权重。"
             f"每组训练 801 次更新，{BASE:,} 个参数。独立重载后在物理卡 2 计时。", "",
             ("S3J 只用监督损失。S3C 另加权重 0.1 的余弦距离，比较决策末位 K2 的第 1、2 步与 K4 的第 2、4 步。"
              if i == 2 else
              "S4J 只用监督损失。S4U 所有题均浅教深，S4A 在浅层正确且置信度至少 0.8 时浅教深，"
              "S4B 在深层正确且浅层错误时深教浅，S4C 合并两个条件。温度为 1，KL 权重 0.1。"), ""]

    def table(name, header, rows):
        lines.extend(["## "+name, "", "| "+" | ".join(header.split())+" |", "|"+"---|"*len(header.split())])
        lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
        lines.append("")

    table("各预算独立评测", "组 K 答对数 准确率% Top2% 置信度% ECE百分点 NLL Brier 毫秒/题",
          ([a, k, show(m["correct_each"]), *(f"{m[key]*100:.4f}" for key in ("top1", "top2", "confidence", "ece10")),
            f"{m['nll']:.6f}", f"{m['brier']:.6f}", f"{m['ms_per_sample']:.4f}"]
           for a, ms in s["metrics"].items() for k, m in ms.items()))
    lines.extend(["置信度为最大选项概率。ECE 汇总所有种子题次，按等宽十箱计算，左闭右开，末箱包含 1。", ""])
    table("浅到深变化和相对监督组的同预算变化",
          "比较 Δ准确率pp 95%区间 改对 改错 净增 换答 同答率% ΔNLL ΔBrier",
          ([name, f"{m['pp']:+.4f}", m["ci95"], show(m["fixed"]), show(m["spoiled"]), show(m["net_each"]),
            show(m["changed_each"]), f"{m['copy_pct']:.4f}", f"{m['delta_nll']:+.6f}", f"{m['delta_brier']:+.6f}"]
           for name, m in s["paired"].items()))
    lines.extend(["左侧减右侧。同答率为两侧预测字母相同的比例，浅到深的同答率即复制率，包含同错。"
                  "改对和改错分别从右侧原错和原对的题目中统计。换答还包括两次均错但答案不同。", ""])
    table(f"净纠错差 · (K{j} − K{i}) 减 {control} 的同项",
          "组 各种子净增差 均差pp 95%区间",
          ([a, show(d["net_each"]), f"{d['pp']:+.4f}", d["ci95"]] for a, d in s["net_gain_delta"].items()))
    lines.extend(["先逐题算配对差并平均种子，再按题干组有放回抽样 10,000 次（62194），取 95% 百分位区间。"
                  "同一题的两模型和浅深预算共同抽样。区间仅反映题干抽样，未校正多重比较。开发集参与选轮。", ""])
    costs, auxiliary = [], []
    for a, items in s["resources"].items():
        for r in items:
            hp = r["hyperparameters"]
            costs.append([a, r["seed"], r["chosen"], hp["microbatch_token_budget"], hp["micro_scale"],
                          r["layer_tokens"], r["train_seconds"], r["train_peak_gib"], r["eval_peak_gib"]])
            for h in r["history"]:
                aux = h["aux"]
                fields = ("active_fraction", "cosine_distance") if i == 2 else (
                    "eligible_a", "eligible_b", "active_1_to_3", "active_3_to_1", "masked_kl_1_to_3", "masked_kl_3_to_1")
                auxiliary.append([a, r["seed"], h["epoch"], *(f"{aux[k]:.6f}" for k in
                                 ("base_loss", "weighted_aux_loss", *fields))])
    table("各轮训练统计", "组 种子 轮 监督损失 加权辅助损失 "+("触发率 余弦距离" if i == 2 else
          "符合A比例 符合B比例 浅教深比例 深教浅比例 浅教深掩码KL 深教浅掩码KL"), auxiliary)
    lines.extend(["比例和损失均以本轮全部训练样本为分母。", ""])
    table("实际成本", "组 种子 选中轮 微批token预算 微批比例 训练层token 训练秒 训练峰值GiB 评测峰值GiB", costs)
    return "\n".join(lines)


def build(run_id, arms, seeds, output_dir, base_dir=ROOT):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id), "Invalid run ID")
    check(len(arms) >= 2 and len(set(arms)) == len(arms) and set(arms) <= set(ARMS), "Invalid arms")
    control = arms[0][:2] + "J"
    check(control in arms and all(a[:2] == control[:2] for a in arms), "Need J and same family")
    check(seeds and len(set(seeds)) == len(seeds) and min(seeds) >= 0, "Invalid seeds")
    rows = dr.report.index_rows("dev")
    check(len(set(r["example_id"] for r in rows)) == len(rows) == 1562, "Invalid dev index")
    groups, gold = [np.asarray([r[key] for r in rows]) for key in ("stem_group", "answer")]
    shared, scores, resources = {}, {}, {}
    for arm in arms:
        entries = []
        for seed in seeds:
            try:
                entries.append(load(Path(base_dir)/run_id, arm, seed, rows, shared))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{arm} s{seed} {exc}") from exc
        scores[arm] = {k: ranks.stack([item[k] for item, _ in entries]) for k in K}
        resources[arm] = [r for _, r in entries]
    metrics, paired, differences = analyze(scores, resources, control, gold, groups)
    summary = dict(run_id=run_id, arms=arms, seeds=seeds, n=len(rows), stems=len(set(groups)), split="dev",
                   control=control, resources=resources, metrics=metrics, paired=paired, net_gain_delta=differences,
                   report_sha256=digest(Path(__file__)), **shared)
    markdown = render(summary)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"predictions.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(verify.HEADER)
        for arm in arms:
            for k, result in scores[arm].items():
                for i, seed in enumerate(seeds):
                    for row, pred, rank in zip(rows, result["pred"][i], result["rank"][i], strict=True):
                        writer.writerow(["dev", row["example_id"], seed, arm, k, "ABCD"[row["answer"]],
                                         "ABCD"[pred], int(rank == 1), rank])
    ranks.write(out/"summary.json", summary)
    with (out/"report.md").open("x", encoding="utf8") as fp:
        fp.write(markdown)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="transfer01")
    p.add_argument("--arms", choices=ARMS, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    build(**vars(args))
    print(args.output_dir / "report.md")
