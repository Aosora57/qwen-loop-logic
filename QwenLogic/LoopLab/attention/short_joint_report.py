"""CPU-only T1 reuse checks, paired factorial comparisons and independent B0 controls."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_audit as baseline
import rank_audit as ranks
import specialize_report as sr
import transfer_report as tr
from verify_decision import ROOT, HERE, REPO, INDEX, GPU2, check, digest, match, read, intervals

from short_joint_witness import CARDS, GPU3, GPU4

# All six original proofs predate the expanded card allowlist.
T101_WITNESS_SHA256 = "e3c3e0ff39a289b1836a15450306562a7f86a4594c93064f4549fcd49db42c7b"
LONG = {"T1A": "S4J", "T1B": "S4A"}
SHORT = {"T1C": "S4J", "T1D": "S4A"}
ARMS = (*LONG, *SHORT)
WINDOW = dict(start=6, end=9, width=4, method="euler")
CONTRASTS = {"C-A": (-1, 0, 1, 0), "D-B": (0, -1, 0, 1), "B-A": (-1, 1, 0, 0),
             "D-C": (0, 0, -1, 1), "(D-C)-(B-A)": (1, -1, -1, 1)}


def card(env):
    uuid = env.get("visible_devices_env")
    check(isinstance(uuid, str) and uuid in CARDS, "Unknown physical GPU UUID")
    return uuid


def short_cards(run, arm, seed, training, evaluation):
    train_gpu, eval_gpu = card(training), card(evaluation)
    if run != "t101":
        check(train_gpu in (GPU3, GPU4) and eval_gpu in (GPU3, GPU4), "Expected card 3 or 4 for new T1C/D")
    elif arm == "T1C" and seed in (43, 44):
        check(train_gpu == {43: GPU3, 44: GPU4}[seed], "Unexpected T1C training GPU")
        check(eval_gpu in (GPU3, GPU4), "Expected T1C evaluation on card 3 or 4")
    else:
        check(train_gpu == eval_gpu == GPU2, "Historical T1C/D requires card 2")
    return dict(train_gpu=train_gpu, train_card=CARDS[train_gpu], eval_gpu=eval_gpu, eval_card=CARDS[eval_gpu])


def witness(folder, run, source, arm, seed, ref, rows, shared, original):
    p = folder/"witness.json"
    meta = read(p)
    expected_sha = T101_WITNESS_SHA256 if run == "t101" else digest(HERE/"short_joint_witness.py")
    match(meta, run_id=run, source_run=source, arm=arm, source_arm=LONG[arm], seed=seed,
          split="dev", n=len(rows), chosen=ref["chosen"], source_hashes=ref["sha256"], exact_k1=True,
          k1_max_abs_diff=0., script_sha256=expected_sha,
          single_sha256=digest(folder/"single.npz"))
    info = meta["provenance"]
    match(info, source_sha256=ref["source_sha256"], model_sha256=shared["validation"]["model"],
          data_manifest=shared["validation"]["manifest"], precision=shared["protocol"]["precision"])
    gpu = card(info["environment"])
    if run == "t101":
        check(gpu == GPU2, "Historical t101 witness requires card 2")
    check(ranks.report._environment(info["environment"]) == shared["protocol"]["environment"], "Witness environment")
    with np.load(folder/"single.npz", allow_pickle=False) as f:
        z = f["logits"]
        check(z.dtype == np.float32 and z.shape == (len(rows), 4), "Witness format")
        ranks.report.validate_score_arrays(f["ids"], f["gold"], z[:, None], rows, [1])
        check(np.array_equal(z, original), "K1 replay differs")
    return dict(witness_sha256=digest(p), single_sha256=meta["single_sha256"], exact_k1=True,
                script_sha256=expected_sha, witness_gpu=gpu, witness_card=CARDS[gpu])


def load_short(root, arm, seed, rows, shared, control):
    path = root/arm/f"s{seed}"
    c, t, ev = [read(path/f) for f in ("config.json", "train.json", "eval_dev.json")]
    hashes = {f: digest(path/f) for f in ("config.json", "train.json", "best.pt", "eval_dev.json", "dev.npz")}
    spec = dict(tr.strategy(SHORT[arm]), window=WINDOW, budgets=[1, 2, 3])
    src = control["source_sha256"].copy()
    src[str((HERE/"short_joint.py").relative_to(REPO))] = digest(HERE/"short_joint.py")
    facts, protocol = shared["validation"], shared["protocol"]
    common = dict(run_id=root.name, arm=arm, seed=seed, params=tr.BASE, new_params=0, deterministic=True, head="letter")
    for obj in (c, t, ev):
        match(obj, **common)
        check(not obj.get("smoke") and not obj.get("short") and obj.get("split", "dev") == "dev", "Non-dev run")
    for obj in (c, t):
        match(obj, base_params=tr.BASE, smoke=False, short=False, gate_path="P0")
    for obj in (c, ev):
        match(obj, budgets=[1, 2, 3], tree=None, source_sha256=src, model_sha256=facts["model"],
              precision=protocol["precision"])
        check(ranks.report._environment(obj["environment"]) == protocol["environment"], "Mismatched environment")
    for obj in (t, ev):
        match(obj, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"])
    match(c, **spec, arm_spec=spec, mode="causal", tied_embeddings=True, trainable_tensors=310,
          new_param_names=[], projection_width=None, hyperparameters=control["hyperparameters"])
    match(c["data"], train=12126, dev=len(rows), train_tokens=2492412, manifest=facts["manifest"])
    match(t, updates=801, selection_k=3, train_tokens=2492412, micro_scale=1., new_param_grads={}, new_param_delta={})
    check(t["device"] in ("cuda", "cuda:0"), "Device mismatch")
    devices = short_cards(root.name, arm, seed, c["environment"], ev["environment"])
    match(ev, split="dev", device=t["device"], n=len(rows), exact_k1=True, k1_max_abs_diff=0.,
          dev_sha256=hashes["dev.npz"], train_sha256=hashes["train.json"], eval_index_sha256=digest(INDEX),
          validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=[1, 2, 3]))
    latency = ev["latency"]
    check(set(latency) == {"1", "2", "3"}, "Missing budget timing")
    match(ev, peak_gib=max(x["peak_gib"] for x in latency.values()))
    for x in latency.values():
        check(x["batch_count"] == 36 and x["peak_gib"] > 0 and x["seconds"] > 0 and
              abs(1000*x["seconds"]/len(rows)-x["ms_per_sample"]) < .0001, "Invalid timing")
    with np.load(path/"dev.npz", allow_pickle=False) as f:
        ids, gold, z = f["ids"], f["gold"], f["logits"]
    check(ids.shape == gold.shape == (len(rows),) and gold.dtype.kind in "iu" and z.dtype == np.float32, "Score format")
    ranks.report.validate_score_arrays(ids, gold, z, rows, [1, 2, 3])
    scores = {k: ranks.rank_scores(z[:, k-1], gold) for k in spec["budgets"]}
    costs = tr.dr.history(t, scores[3], spec, seed)
    check(costs == [2499425*64]*3, "Short-path layer cost")
    for row in t["history"]:
        tr.validate_aux(SHORT[arm], row)
        d = row["dev"]
        check(0 <= d["correct"] <= len(rows) and abs(100*d["correct"]/len(rows)-d["pct"]) < .000101
              and 0 <= d["nll"] < np.inf and 0 <= d["brier"] <= 2, "Invalid epoch scores")
    return scores, dict(**common, chosen=t["chosen"], sha256=hashes, source_sha256=src,
                        train_tokens=t["train_tokens"], layer_tokens=t["layer_tokens"], exact_k1=True,
                        hyperparameters=c["hyperparameters"], train_seconds=t["total_seconds"], train_peak_gib=t["peak_gib"],
                        eval_peak_gib=ev["peak_gib"], **devices, latency=latency, history=t["history"])


def load(run_id, source_run, seeds, reuse_only=False, base=ROOT):
    check(run_id != source_run and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", r)
                                       for r in (run_id, source_run)), "Invalid runs")
    check(seeds and len(set(seeds)) == len(seeds) and set(seeds) <= {42, 43, 44}, "Invalid seeds")
    rows = ranks.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    y = np.array([r["answer"] for r in rows])
    check(len(set(ids)) == len(rows) == 1562, "Invalid index")
    shared, resources, items = {}, {}, {}
    for seed in seeds:
        refs = {}
        for arm, src in LONG.items():
            scored, ref = tr.load(base/source_run, src, seed, rows, shared)
            match(ref["hyperparameters"], micro_scale=1., microbatch_token_budget=2350)
            with np.load(base/source_run/src/f"s{seed}"/"dev.npz", allow_pickle=False) as data:
                proof = witness(base/run_id/arm/f"s{seed}", run_id, source_run, arm, seed, ref, rows, shared,
                                data["logits"][:, 0])
            match(ref, eval_gpu=GPU2)
            ref.update(witness=proof, eval_card=CARDS[ref["eval_gpu"]])
            refs[src] = ref
            resources.setdefault(arm, []).append(ref)
            items.setdefault(arm, []).append(scored)
        if reuse_only:
            continue
        for arm, src in SHORT.items():
            scored, ref = load_short(base/run_id, arm, seed, rows, shared, refs[src])
            resources.setdefault(arm, []).append(ref)
            items.setdefault(arm, []).append(scored)
        ref, _ = sr.reference(base/"decision01", "B0", seed, ids, y, shared)
        with np.load(base/"decision01/B0"/f"s{seed}"/"dev.npz", allow_pickle=False) as data:
            scored = {1: ranks.rank_scores(data["logits"][:, 0], y)}
        match(ref, eval_gpu=GPU2)
        ref["eval_card"] = CARDS[ref["eval_gpu"]]
        resources.setdefault("B0", []).append(ref)
        items.setdefault("B0", []).append(scored)
    scores = {a: {k: ranks.stack([item[k] for item in values]) for k in ([1] if a == "B0" else [1, 2, 3])}
              for a, values in items.items()}
    return scores, resources, rows, shared


def factorial(scores, groups):
    # Compute within-item contrasts before any aggregation or resampling.
    hit = {k: np.stack([scores[a][k]["rank"] == 1 for a in ARMS]).astype(int) for k in (1, 3)}
    results = {}
    for label, coeff in CONTRASTS.items():
        results[label] = {}
        for name, z in (("K3", hit[3]), ("K1", hit[1]), ("gain", hit[3]-hit[1])):
            diff = np.tensordot(coeff, z, axes=1)
            results[label][name] = dict(net_each=diff.sum(1).tolist(), pp=float(diff.mean()*100),
                                        ci95=intervals(diff, groups)[0])
    return results


def k2_events(b, k1, k2, k3):
    """Rows pair the same seed, columns the same dev ID. Each mask counts a direction separately."""
    bits = baseline.combination(b, k1, k2)
    events = {}
    for label, mask in (("K2→K3 改对", ~k2 & k3), ("K2→K3 改错", k2 & ~k3),
                        ("001", bits == 1), ("110", bits == 6)):
        counts = mask.sum(axis=0)
        events[label] = dict(each=mask.sum(axis=1).tolist(), total=int(counts.sum()),
                             unique=int((counts > 0).sum()),
                             at_least_two=int((counts >= 2).sum()) if len(mask) >= 2 else None,
                             all_three=int((counts == 3).sum()) if len(mask) == 3 else None)
    return dict(decomposition=baseline.decompose(bits), events=events)


def k2_diagnostics(scores, groups, seeds):
    """Only use the selected K3 checkpoint. Slice paired rows by seed identity."""
    cohorts = [(s,) for s in sorted(seeds)]
    if {43, 44} <= set(seeds) and len(seeds) == 3:
        cohorts.append((43, 44))
    if len(seeds) > 1:
        cohorts.append(tuple(sorted(seeds)))
    labels = {"B0": scores["B0"][1]}
    for arm in SHORT:
        labels.update({f"{arm[-1]}{k}": scores[arm][k] for k in (1, 2, 3)})
    comparisons = [(a+"2", b) for a in ("C", "D") for b in ("B0", a+"1", a+"3")] + [("D2", "C2")]
    output = {}
    for subset in cohorts:
        idx = [seeds.index(seed) for seed in subset]
        points = {name: {k: v[idx] for k, v in item.items()} for name, item in labels.items()}
        metrics = {name: dict(ranks.metrics(x), correct=int((x["rank"] == 1).sum()),
                              correct_each=(x["rank"] == 1).sum(1).tolist()) for name, x in points.items()}
        paired = {a+"-"+b: baseline.paired(points[b], points[a], groups) for a, b in comparisons}
        diagnostics = {a: k2_events(*(points[key]["rank"] == 1 for key in ("B0", a[-1]+"1", a[-1]+"2", a[-1]+"3")))
                       for a in SHORT}
        output["/".join(map(str, subset))] = dict(seeds=list(subset), metrics=metrics, paired=paired,
                                                k2_events=diagnostics)
    return output


def analyze(scores, rows, seeds):
    metrics, paired, codes = {}, {}, {}
    groups = np.array([r["stem_group"] for r in rows])
    base = scores["B0"][1]
    for arm, values in scores.items():
        metrics[arm] = {str(k): dict(ranks.metrics(v), correct_each=(v["rank"] == 1).sum(1).tolist())
                        for k, v in values.items()}
        if arm == "B0":
            continue
        low, deep = values[1], values[3]
        bits = baseline.combination(*(p["rank"] == 1 for p in (base, low, deep)))
        codes[arm] = {str(seed): baseline.decompose(bits[j]) for j, seed in enumerate(seeds)}
        codes[arm]["all"] = baseline.decompose(bits)
        for name, x, y in (("K1-B0", base, low), ("K3-K1", low, deep), ("K3-B0", base, deep)):
            paired[f"{arm} {name}"] = baseline.paired(x, y, groups)
    for label, coeff in list(CONTRASTS.items())[:4]:
        a, b = ARMS[coeff.index(1)], ARMS[coeff.index(-1)]
        for k in (1, 3):
            paired[f"{label} K{k}"] = baseline.paired(scores[b][k], scores[a][k], groups)
    return dict(metrics=metrics, paired=paired, decomposition=codes, effects=factorial(scores, groups),
                k2_diagnostics=k2_diagnostics(scores, groups, seeds))


def render(s):
    def show(xs):
        return " / ".join(map(str, xs))
    lines = ["# T1 · 窗口方案与正确保持监督", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组，种子顺序为 {show(s['seeds'])}。"
             f"A、B 分别复用 {s['source_run']} 的 S4J、S4A，窗口 [9,18]。C、D 使用 [6,9]。"
             "A、C 为普通联合训练，B、D 在浅层正确且最大概率至少 0.8 时加入浅到深 KL，温度 1，权重 0.1，全批分母。"
             "各组用同样的 2,350 token 微批上限，K1、K3 各占监督损失一半，801 次更新，按 K3 选轮。"
             "四组 K1 均通过同一权重单遍逐值复核。独立训练的 B0 为另一个对照。", ""]

    def table(title, header, rows):
        lines.extend(["## "+title, "", "| "+" | ".join(header.split())+" |", "|"+"---|"*len(header.split())])
        lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
        lines.append("")

    table("两因素配对对照", "比较 终点 各种子正确数差 均差pp 95%区间",
          ([label, "K3−K1" if key == "gain" else key, show(v["net_each"]), f"{v['pp']:+.4f}", v["ci95"]]
           for label, entries in s["effects"].items() for key, v in entries.items()))
    lines.extend(["主交互为 K3 的 (D−C)−(B−A)，正值表示保持监督在短窗口的收益更大。"
                  "K1 为起点，K3−K1 为同权重净纠错，K2 仅作部署诊断。长短方案同时改变位置和长度，"
                  "每 token 训练前向分别调用 76、64 层，无法单独识别位置或等算力效应。"
                  "先逐题计算对比并平均种子，再按题干组有放回抽样 10,000 次（62194），区间仅反映题干抽样。"
                  "开发集参与选轮，没有校正多重比较。", ""])
    table("逐预算表现", "组 K 正确数 准确率% 平均排名 NLL Brier 最大概率% ECE百分点",
          ([a, k, show(m["correct_each"]), f"{100*m['top1']:.4f}", f"{m['mean_rank']:.4f}", f"{m['nll']:.6f}",
            f"{m['brier']:.6f}", f"{100*m['confidence']:.4f}", f"{100*m['ece10']:.4f}"]
           for a, items in s["metrics"].items() for k, m in items.items()))
    table("起点、纠错和跨模型变化", "比较 改对 改错 净增 均差pp 95%区间 同答率% 排名上升 下降 ΔNLL ΔBrier",
          ([label, p["fixed"], p["spoiled"], p["net"], f"{p['delta_pp']:+.4f}", p["ci95"],
            f"{p['same_pct']:.4f}", p["rank_better"], p["rank_worse"], f"{p['delta_nll']:+.6f}",
            f"{p['delta_brier']:+.6f}"] for label, p in s["paired"].items()))
    lines.extend(["各项由右侧到左侧计数。改对、改错和排名变化按种子题次合计。"
                  "以下三位码依次为 B0、K1、K3 的命中标记。净恢复 = 101−110，净新增 = 001−010。", ""])
    table("三位码与净纠错", "组 种子 "+" ".join(baseline.BITS)+" 净恢复 净新增 总新增 总丢失",
          ([a, j, *m["counts"].values(), m["net_recovery"], m["net_new"], m["added"], m["lost"]]
           for a, values in s["decomposition"].items() for j, m in values.items()))

    lines.extend(["K2 仅用于部署诊断，主终点仍为 K3 的交互。C2、D2 分别表示 T1C 和 T1D 的 K2，"
                  "使用各自按 K3 选中的权重。42 为首筛，43 和 44 为追加种子，合并行按题次计数。"
                  "同一开发集反复用于筛选和选轮，追加种子无法消除选择偏差。", ""])
    table("短窗口 K2 诊断 · 分种子表现", "种子 路线 各正确数 合计 正确率% NLL Brier 最大概率% ECE百分点",
          ([label, key, show(m["correct_each"]), m["correct"], f"{100*m['top1']:.4f}", f"{m['nll']:.6f}",
            f"{m['brier']:.6f}", f"{100*m['confidence']:.4f}", f"{100*m['ece10']:.4f}"]
           for label, data in s["k2_diagnostics"].items() for key, m in data["metrics"].items()))
    table("短窗口 K2 诊断 · 左减右", "种子 比较 改对 改错 净增 均差pp 95%区间 ΔNLL ΔBrier",
          ([label, key, p["fixed"], p["spoiled"], p["net"], f"{p['delta_pp']:+.4f}", p["ci95"],
            f"{p['delta_nll']:+.6f}", f"{p['delta_brier']:+.6f}"]
           for label, data in s["k2_diagnostics"].items() for key, p in data["paired"].items()))

    table("短窗口 K2 诊断 · 三位码依次为 B0、K1、K2",
          "组 种子 "+" ".join(baseline.BITS)+" 净恢复 净新增 总新增 总丢失",
          ([a, label, *m["counts"].values(), m["net_recovery"], m["net_new"], m["added"], m["lost"]]
           for label, data in s["k2_diagnostics"].items() for a, events in data["k2_events"].items()
           for m in [events["decomposition"]]))
    lines.extend(["下表从 K2 到 K3 统计改对、改错，方向与上方 K2 减 K3 相反。"
                  "001 表示 B0、K1 均错而 K2 正确，110 表示 B0、K1 均对而 K2 错误。"
                  "重合按同一题号出现该事件的种子数计，至少两次包含三次。种子不足时用横线表示。", ""])
    combined = s["k2_diagnostics"]["/".join(map(str, sorted(s["seeds"])))]
    table("短窗口 K2 诊断 · 按题号跨种子重合",
          "组 事件 各种子题次（"+"／".join(map(str, combined["seeds"]))+"） 合计题次 不同题号 ≥2种子 全3种子",
          ([a, key, show(event["each"]), event["total"], event["unique"],
            *[event[k] if event[k] is not None else "—" for k in ("at_least_two", "all_three")]]
           for a, events in combined["k2_events"].items() for key, event in events["events"].items()))

    def resources():
        for a, values in s["resources"].items():
            for r in values:
                rates = [round(h["aux"]["active_1_to_3"], 5) for h in r.get("history", [])]
                for k in s["metrics"][a]:
                    t = r["latency"][k]
                    yield [a, r["seed"], r["chosen"], show(rates) or "—", r["params"], r["layer_tokens"],
                           r["train_seconds"], r["train_peak_gib"], r["eval_card"],
                           r.get("witness", {}).get("witness_card", "—"), k, t["ms_per_sample"],
                           f"{1000*t['seconds']/t['batch_count']:.4f}", t["peak_gib"]]
    table("资源和训练触发比例", "组 种子 选轮 各轮触发比例 参数 层token 更新秒 训练峰值GiB 评测卡 单遍复核卡 K 毫秒/题 毫秒/批 评测峰值GiB", resources())
    lines.append("层 token 含填充，同一模型的各预算行重复列示训练成本。评测卡为原始计时的物理卡号。"
                 "单遍复核卡仅用于 A、B 的同权重验证。延迟仅在相同物理卡和计时条件下比较，跨卡记录分开列示。"
                 "显存为框架分配峰值。"
                 "最大概率十个等宽箱合并所有题次计算 ECE。")
    return "\n".join(lines)+"\n"


def build(run_id, source_run, seeds, output_dir=None, reuse_only=False, base=ROOT):
    if not reuse_only:
        check(output_dir is not None, "Specify --output-dir")
        out = Path(output_dir)
        if out.exists():
            raise FileExistsError(out)
    scores, resources, rows, shared = load(run_id, source_run, seeds, reuse_only, base)
    if reuse_only:
        for a, records in resources.items():
            for r in records:
                print(a, r["arm"], r["seed"], "chosen", r["chosen"], "K1 exact", r["witness"]["exact_k1"])
        return resources
    s = dict(run_id=run_id, source_run=source_run, split="dev", seeds=seeds, arms=list(ARMS), n=len(rows),
             stems=len(set(r["stem_group"] for r in rows)), primary="(D-C)-(B-A) K3", resources=resources,
             protocol=shared["protocol"], validation=shared["validation"], report_sha256=digest(Path(__file__)),
             **analyze(scores, rows, seeds))
    md = render(s)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"predictions.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow("split id group seed arm gold B0 K1 K2 K3 B0_rank K1_rank K2_rank K3_rank BLD B0_K1_K2".split())
        for a in ARMS:
            points = [scores["B0"][1], *(scores[a][k] for k in (1, 2, 3))]
            for j, seed in enumerate(seeds):
                for i, r in enumerate(rows):
                    ranks_ = [int(p["rank"][j, i]) for p in points]
                    w.writerow(["dev", r["example_id"], r["stem_group"], seed, a, "ABCD"[r["answer"]],
                                *["ABCD"[p["pred"][j, i]] for p in points], *ranks_,
                                "".join(str(int(ranks_[l] == 1)) for l in (0, 1, 3)),
                                "".join(str(int(r == 1)) for r in ranks_[:3])])
    with (out/"report.md").open("x", encoding="utf8") as fp:
        fp.write(md)
    s["predictions_sha256"] = digest(out/"predictions.csv")
    ranks.write(out/"summary.json", s)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="t101")
    p.add_argument("--source-run", default="transfer01")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--reuse-only", action="store_true")
    args = p.parse_args()
    build(**vars(args))
    if not args.reuse_only:
        print(args.output_dir/"report.md")
