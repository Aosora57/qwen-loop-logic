"""S6 exploratory development-set audit. Read-only inputs, CPU, new output directory."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_report as dr
import frozen_report as frozen
import rank_audit as ranks
import verify_decision as verify
from verify_decision import GPU2, HERE, INDEX, REPO, ROOT, check, digest, match, read

WINDOW = {"S6E": "w4_early_euler", "S6H": "w4_early_heavy_ball", "S6M": "w4_middle_euler"}
CROSS = {"S6E": "heavy_ball", "S6H": "euler", "S6M": "heavy_ball"}
BASE = 596049920


def references(run, source, seed, ids, gold, groups, shared):
    # Verifies the archived B0 training and independently reloads the full
    # sweep, including IDs, groups, K1 logits and all frozen report metrics.
    scores, _ = frozen.audit(run, source, seed, ids, gold, groups, shared)
    folder = ROOT / run / "B0" / f"s{seed}"
    meta = read(folder/"summary.json")
    b0 = meta["source"]
    match(b0, layer_tokens=3*2499425*28)
    hashes = {name: digest(folder/name) for name in ("summary.json", "scores.npz")}
    labels = {"B0": "B0", **{"F"+a[-1]: name for a, name in WINDOW.items()}}
    timings = {key: meta["results"][name]["timing"] for key, name in labels.items()}
    return {k: scores[name] for k, name in labels.items()}, dict(source=b0, sha256=hashes, latency=timings)


def predictions(path, rows):
    with np.load(path/"dev.npz", allow_pickle=False) as data:
        ids, gold, z = data["ids"], data["gold"], data["logits"]
    check(ids.shape == gold.shape == (len(rows),) and gold.dtype.kind in "iu" and z.dtype == np.float32,
          "Wrong K1/K2 score format")
    dr.report.validate_score_arrays(ids, gold, z, rows, [1, 2])
    with np.load(path/"cross.npz", allow_pickle=False) as data:
        check(np.array_equal(data["ids"], ids) and np.array_equal(data["gold"], gold), "Cross index mismatch")
        switched = data["logits"]
    check(switched.shape == (len(rows), 4) and switched.dtype == np.float32, "Wrong cross score format")
    return {key: ranks.rank_scores(x, gold) for key, x in (("K1", z[:, 0]), ("K2", z[:, 1]), ("cross", switched))}


def load(run, arm, seed, rows, shared, reference, anchor):
    path = ROOT / run / arm / f"s{seed}"
    c, t, ev = [read(path/name) for name in ("config.json", "train.json", "eval_dev.json")]
    hashes = {f: digest(path/f) for f in ("config.json", "train.json", "eval_dev.json", "best.pt", "dev.npz", "cross.npz")}
    b0 = reference["source"]
    protocol, facts = shared["protocol"], shared["validation"]
    files = b0["source_sha256"].copy()
    for name in ("frozen_sweep.py", "momentum_train.py"):
        files[str((HERE/name).relative_to(REPO))] = digest(HERE/name)
    spec = dict(verify.strategy("E0"), joint_budgets=[2], selection_budget=2, budgets=[1, 2],
                window=frozen.PLAN[WINDOW[arm]])
    hp = dict(b0["hyperparameters"], budget_sampling="fixed K2")
    match(hp, micro_scale=1.)
    common = dict(run_id=run, arm=arm, seed=seed, params=BASE, new_params=0, deterministic=True, head="letter")
    for obj in (c, t, ev):
        match(obj, **common)
        check(not obj.get("short") and not obj.get("smoke") and obj.get("split", "dev") == "dev", "Non-dev run")
    for obj in (c, t):
        match(obj, gate_path="P0", smoke=False, short=False, base_params=BASE)
    for obj in (c, ev):
        match(obj, tree=None, budgets=[1, 2], precision=protocol["precision"], model_sha256=facts["model"],
              source_sha256=files)
        check(dr.report._environment(obj["environment"]) == protocol["environment"], "Mismatched environment")
    for obj in (t, ev):
        match(obj, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"])
    match(c, **spec, arm_spec=spec, mode="causal", tied_embeddings=True, trainable_tensors=310,
          projection_width=None, new_param_names=[], hyperparameters=hp)
    match(c["data"], train=12126, dev=len(rows), manifest=facts["manifest"], train_tokens=2492412)
    match(c["frozen_replay"], name=WINDOW[arm], exact_k1=True, exact_k2=True,
          scores_sha256=anchor["sha256"]["scores.npz"], summary_sha256=anchor["sha256"]["summary.json"],
          checkpoint_sha256=anchor["source"]["sha256"]["best.pt"])
    match(t, updates=801, selection_k=2, micro_scale=1., train_tokens=2492412, new_param_delta={}, new_param_grads={})
    check(t["device"] in ("cuda", "cuda:0"), "Unexpected device")
    match(ev["environment"], visible_devices_env=GPU2)
    match(ev, split="dev", n=len(rows), device=t["device"], eval_index_sha256=digest(INDEX),
          cross_method=CROSS[arm], cross_sha256=hashes["cross.npz"], train_sha256=hashes["train.json"],
          dev_sha256=hashes["dev.npz"], validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=[1, 2]))
    check(set(ev["latency"]) == {"1", "2"}, "Wrong timing keys")
    match(ev, peak_gib=max(x["peak_gib"] for x in ev["latency"].values()))
    latency = {"K1": ev["latency"]["1"], "K2": ev["latency"]["2"], "cross": ev["cross_latency"]}
    for item in latency.values():
        frozen.require_timing(item, len(rows))
    scores = predictions(path, rows)
    costs = dr.history(t, scores["K2"], spec, seed)
    check(costs == [2499425*32]*3, "Unexpected K2 layer-token cost")
    for row in t["history"]:
        d = row["dev"]
        check(d["n"] == len(rows) and abs(d["pct"]-100*d["correct"]/len(rows)) < .000101 and
              0 <= d["correct"] <= len(rows) and 0 <= d["brier"] <= 2 and 0 <= d["nll"] < np.inf, "Epoch score")
    return scores, dict(**common, sha256=hashes, source_sha256=files, hyperparameters=hp, chosen=t["chosen"],
                        window=spec["window"], cross_method=CROSS[arm], train_tokens=t["train_tokens"],
                        layer_tokens=t["layer_tokens"], train_seconds=t["total_seconds"], train_peak_gib=t["peak_gib"],
                        eval_gpu=GPU2, latency=latency, history=t["history"], frozen_replay=c["frozen_replay"])


def contrasts():
    for category, a, b in (("动量", "S6H", "S6E"), ("前段减中段", "S6E", "S6M")):
        yield category+"，匹配训练", a+"@K2", b+"@K2"
        yield category+"，冻结", "F"+a[-1], "F"+b[-1]
    for a in WINDOW:
        normal, one, cross, replay = a+"@K2", a+"@K1", a+"@cross", "F"+a[-1]
        yield "匹配训练减冻结", normal, replay
        yield "冻结减独立单遍", replay, "B0"
        yield "主预算减独立单遍", normal, "B0"
        yield "同权重增加预算", normal, one
        yield "同预算不同训练", one, "B0"
        yield "切换减原方法", cross, normal
    yield "固定 Euler 推理", "S6H@cross", "S6E@K2"
    yield "固定动量推理", "S6H@K2", "S6E@cross"


def analyze(scores, timings, gold, groups):
    metrics, paired = {}, {}
    for key, x in scores.items():
        m = ranks.metrics(x)
        m.update(correct_each=(x["rank"] == 1).sum(1).tolist(),
                 ms_per_sample=float(np.mean([t["ms_per_sample"] for t in timings[key]])),
                 peak_gib=max(t["peak_gib"] for t in timings[key]))
        metrics[key] = m
    for category, a, b in contrasts():
        x, y = scores[a], scores[b]
        p = verify.compare(x["pred"], y["pred"], gold, groups)
        wrong = (x["rank"] != 1) & (y["rank"] != 1) & (x["pred"] != y["pred"])
        p.update(category=category, wrong_switch=wrong.sum(1).tolist(),
                 net_each=(np.asarray(p["fixed"])-p["spoiled"]).tolist(),
                 delta_nll=metrics[a]["nll"]-metrics[b]["nll"], delta_brier=metrics[a]["brier"]-metrics[b]["brier"])
        paired[a+" - "+b] = p
    return metrics, paired


def render(s):
    def show(values):
        return " / ".join(map(str, values))

    lines = [f"# S6 · 四层窗口与动量的探索性对照 · {s['run_id']}", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组，种子顺序为 {show(s['seeds'])}。"
             f"窗口来自 {s['frozen_run']} 的开发集筛选，本次同一开发集又用于选轮，结果不能视为独立验证。", "",
             f"B0 是 {s['source_run']} 独立单遍训练的基准。FE、FH、FM 使用原 B0 权重做冻结回放，"
             "分别对应 S6E、S6H、S6M 的 K2 规则，未增加训练。冻结 K1 与 B0 分数逐值相同。实现一致性检查固定种子 42，结果比较按相同种子配对。"
             "S6 各组从预训练权重独立微调，固定 K2，按 K2 开发集正确数、较低 NLL、较早轮次选权重。", "",
             "S6E 和 S6H 重复前段 [6,9]，S6M 重复中段 [12,15]，层号从 0 开始且包含两端。"
             "K2 将整个四层块计算两次，步长 0.5，初始位移 0。S6E 与 S6M 使用 Euler，S6H 使用 Heavy-ball（β=0.5）。"
             "cross 在同一选中权重和窗口上切换两种方法。K1 在该权重上按普通 28 层单遍前向。", ""]

    def table(title, header, rows):
        lines.extend(["## "+title, "", "| "+" | ".join(header.split())+" |", "|"+"---|"*len(header.split())])
        lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
        lines.append("")

    table("准确率、概率质量和推理成本", "路线 正确数 准确率% Top2% 置信度% ECE百分点 NLL Brier 毫秒/题 题/秒 峰值GiB",
          ([key, show(m["correct_each"]), *(f"{100*m[k]:.4f}" for k in ("top1", "top2", "confidence", "ece10")),
            f"{m['nll']:.6f}", f"{m['brier']:.6f}", f"{m['ms_per_sample']:.4f}",
            f"{1000/m['ms_per_sample']:.2f}", m["peak_gib"]] for key, m in s["metrics"].items()))
    lines.extend(["置信度取最大选项概率，ECE 按全部种子题次分十个等宽箱，末箱含 1。"
                  "计时均用物理卡 2，B0 取冻结回放的 K1 计时。吞吐按平均时延换算，峰值取各种子最大值。", ""])
    table("配对变化", "对照 左减右 各种子差pp 均差pp 95%区间 改对 改错 净增 双错换答 换答率% ΔNLL ΔBrier",
          ([p["category"], label, show(p["each"]), p["pp"], p["ci95"], show(p["fixed"]), show(p["spoiled"]),
            show(p["net_each"]), show(p["wrong_switch"]), p["answer_change_rate"],
            f"{p['delta_nll']:+.6f}", f"{p['delta_brier']:+.6f}"] for label, p in s["paired"].items()))
    lines.extend(["改对与改错从右侧到左侧统计，换答包含双错换答。K2 与自身 K1 的差异反映同一权重下的预算和更新规则变化。"
                  "K2 与 B0 的差异还包含训练和选轮变化。固定推理方法的两行只改变前段模型的训练方法及相应选轮。"
                  "逐题平均种子差，再按题干组配对重采样 10,000 次（62194），列出准确率差的 95% 百分位区间。"
                  "区间只反映题干抽样，未校正多重比较。", ""])
    table("训练成本", "组 种子 选中轮 训练层token 秒 峰值GiB",
          ([arm, r["seed"], r["chosen"], r["layer_tokens"], r["train_seconds"], r["train_peak_gib"]]
           for arm, records in s["resources"].items() for r in records))
    lines.extend(["各组 596,049,920 个参数，均无额外参数，训练 3 轮共 801 次更新。"
                  "层 token 包含填充。B0 和 K1 执行 28 层，K2 执行 32 层。", ""])
    return "\n".join(lines)


def build(run_id, source_run, frozen_run, seeds, output_dir):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    runs = (run_id, source_run, frozen_run)
    check(len(set(runs)) == 3 and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", r) for r in runs), "Invalid run IDs")
    check(seeds and len(set(seeds)) == len(seeds) and min(seeds) >= 0, "Invalid seeds")
    rows = dr.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    check(len(set(ids)) == len(rows) == 1562, "Invalid dev index")
    gold, groups = [np.array([r[key] for r in rows]) for key in ("answer", "stem_group")]
    shared, items, timings, frozen_records = {}, {}, {}, []
    resources = {key: [] for key in ("B0", *WINDOW)}
    # The implementation parity check is fixed at s42 even when scoring other seeds.
    anchor_scores, anchor = references(frozen_run, source_run, 42, ids, gold, groups, shared)
    for seed in seeds:
        values, ref = ((anchor_scores, anchor) if seed == 42 else
                       references(frozen_run, source_run, seed, ids, gold, groups, shared))
        frozen_records.append(ref)
        resources["B0"].append(ref["source"])
        for key, value in values.items():
            items.setdefault(key, []).append(value)
            timings.setdefault(key, []).append(ref["latency"][key])
        for arm in WINDOW:
            try:
                values, resource = load(run_id, arm, seed, rows, shared, ref, anchor)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{arm} s{seed} {exc}") from exc
            resources[arm].append(resource)
            for key, value in values.items():
                label = arm+"@"+key
                items.setdefault(label, []).append(value)
                timings.setdefault(label, []).append(resource["latency"][key])
    scores = {k: ranks.stack(value) for k, value in items.items()}
    metrics, paired = analyze(scores, timings, gold, groups)
    s = dict(run_id=run_id, source_run=source_run, frozen_run=frozen_run, seeds=seeds, split="dev",
             exploratory=True, replay_anchor_seed=42, n=len(rows), stems=len(set(groups)), metrics=metrics, paired=paired,
             resources=resources, frozen=frozen_records, protocol=shared["protocol"], validation=shared["validation"],
             report_sha256=digest(Path(__file__)))
    md = render(s)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"predictions.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow("split id seed route gold pred correct gold_rank confidence gold_probability".split())
        for label, x in scores.items():
            for i, seed in enumerate(seeds):
                for j, ident in enumerate(ids):
                    rank = x["rank"][i, j]
                    w.writerow(["dev", ident, seed, label, "ABCD"[gold[j]], "ABCD"[x["pred"][i, j]], int(rank == 1),
                                rank, x["confidence"][i, j], x["gold_p"][i, j]])
    ranks.write(out/"summary.json", s)
    with (out/"report.md").open("x", encoding="utf8") as fp:
        fp.write(md)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="s601")
    p.add_argument("--source-run", default="decision01")
    p.add_argument("--frozen-run", default="frozen01")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    build(**vars(args))
    print(args.output_dir/"report.md")
