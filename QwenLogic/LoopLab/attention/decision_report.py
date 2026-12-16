"""Validate and report a matched rectangle of decision_train development runs on CPU."""
import argparse
import csv
import math
from pathlib import Path
import random
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank_audit import ROOT, read, report, require, sha, write, rank_scores
from verify_pilot import manifest
from attention.decision import ARMS, WIDTH
import attention_train as tr

HERE = Path(__file__).resolve().parent
BASE = 596049920
expect = report._expect


def sources(tree):
    result = tr.source_hashes()
    for name in ["decision.py", "decision_train.py"] + (["tree.py"] if tree else []):
        result[str((HERE / name).relative_to(tr.ROOT))] = sha(HERE / name)
    return result


def history(train, scores, spec, seed):
    rows = train["history"]
    require(len(rows) == 3, "Expected three epochs")
    best = None
    rng = random.Random(2026 + seed)
    for ep, row in enumerate(rows, 1):
        hist = [0] * 5
        for _ in range(267):
            budget = rng.randint(1, 4)
            for k in spec["joint_budgets"] or [1 if spec["single"] else budget]:
                hist[k] += 1
        dev = row["dev"]
        expect(dev, n=len(scores["rank"]))
        require(all(math.isfinite(x) and x > 0 for x in
                    (row["layer_tokens"], row["seconds"], row["peak"], row["loss"])), "Invalid resources")
        rank = dev["correct"], -dev["nll"]
        selected = best is None or rank > best
        expect(row, epoch=ep, selected=selected, budget_hist=hist)
        if selected:
            best, chosen = rank, ep
    costs = [r["layer_tokens"] for r in rows]
    expect(train, chosen=chosen, layer_tokens=sum(costs), peak_gib=max(r["peak"] for r in rows))
    require(abs(train["total_seconds"] - sum(r["seconds"] for r in rows)) <= .00201, "Training time mismatch")
    selected_dev = rows[chosen - 1]["dev"]
    hit = scores["rank"] == 1
    expect(selected_dev, correct=int(hit.sum()))
    for key, value, tol in (("pct", hit.mean()*100, .000101), ("nll", scores["nll"].mean(), 2.1e-6),
                            ("brier", scores["brier"].mean(), 2.1e-6)):
        require(abs(value - selected_dev[key]) <= tol, f"Selected dev {key} differs from reloaded checkpoint")
    return costs


def recipe(spec, scale):
    require(0 < scale <= 1, "Invalid micro scale")
    sampling = ("independent K1,K3; mean loss" if spec["joint_budgets"] else
                "uniform 1..4 for partition, execute K=1" if spec["single"] else "uniform 1..4 per batch")
    hp = dict(tr.HYPER, micro_scale=scale, microbatch_token_budget=tr.MICRO_TOKEN_BUDGET,
              optimizer_fused=True, budget_sampling=sampling)
    if spec["ranking_weight"]:
        hp["loss"] += "+0.1*softplus(max_wrong-gold)"
    return hp


def load(folder, arm, seed, run, rows, facts, paired):
    spec = ARMS[arm]
    c, t, ev = [read(folder / f) for f in ("config.json", "train.json", "eval_dev.json")]
    for obj in (c, t, ev):
        require(not obj.get("short") and not obj.get("smoke") and obj.get("split", "dev") == "dev",
                "Only completed dev runs are admissible")
    head, tree, budgets = spec["head"], spec["tree"], spec["budgets"]
    names = [] if head == "letter" else ["head.query.weight", "head.key.weight"]
    if head in ("residual", "cosine"):
        names.insert(0, "head.alpha" if head == "residual" else "head.log_scale")
    extra = 0 if not names else 2 * 1024 * WIDTH + int(len(names) == 3)
    precision = c["precision"]
    det = c["deterministic"]
    require(type(det) is bool and type(precision["matmul_tf32"]) is bool, "Invalid precision settings")
    expect(precision, gate_path="P0", base="bfloat16", autocast="bfloat16", master="float32",
           projection="bfloat16", multiply="bfloat16", delta_projection=None, local_tf32=None,
           deterministic=det, readout="float32")
    if det:
        expect(precision, cublas_workspace_config=":4096:8")
    env = report._environment(c["environment"])
    scale = c["hyperparameters"]["micro_scale"]
    common = dict(run_id=run, seed=seed, arm=arm, params=BASE+extra, new_params=extra, deterministic=det)
    train_fields = dict(base_params=BASE, gate_path="P0", smoke=False, short=False)
    provenance = dict(source_sha256=sources(tree), model_sha256=facts["model"], precision=precision)
    expect(c, **common, **train_fields, **spec, **provenance, arm_spec=spec, tied_embeddings=True,
           projection_width=WIDTH if names else None, new_param_names=names, mode=tree or "causal",
           trainable_tensors=310 + len(names), hyperparameters=recipe(spec, scale))
    data = c["data"]
    expect(data, train=12126, dev=len(rows), test=1594, manifest=facts["manifest"])
    neutral = tree == "R2C"
    nt = data["train_tokens"]
    require(nt > 0 and (neutral or nt == 2492412), "Unexpected training token count")
    shared = dict(environment=env, micro_scale=scale, precision=precision)
    require(report._environment(ev["environment"]) == env and shared == paired.setdefault("protocol", shared),
            "Paired training/evaluation environment, precision or microbatch mismatch")
    require(nt == paired.setdefault(("tokens", neutral), nt), "Token count mismatch")
    hashes = {f: sha(folder / f) for f in ("config.json", "train.json", "dev.npz", "eval_dev.json", "best.pt")}
    # str(y.device) includes the logical index under single-GPU visibility.
    require(t["device"] in ("cuda", "cuda:0"), "Unexpected training device")
    identity = dict(**common, device=t["device"], config_sha256=hashes["config.json"],
                    checkpoint_sha256=hashes["best.pt"])
    expect(t, **identity, **train_fields, head=head, train_tokens=nt, selection_k=spec["selection_budget"],
           updates=801, micro_scale=scale)
    for key in ("new_param_grads", "new_param_delta"):
        require(set(t[key]) == set(names) and all(0 < x < math.inf for x in t[key].values()), key)
    expect(ev, **identity, **provenance, head=head, tree=tree, split="dev", n=len(rows), budgets=budgets,
           eval_index_sha256=facts["manifest"]["eval_index_sha256"],
           validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=budgets))
    latency = ev["latency"]
    require(set(latency) == set(map(str, budgets)), "Incomplete timing")
    for timing in latency.values():
        require(timing["batch_count"] == 36 and timing["peak_gib"] > 0 and timing["seconds"] > 0 and
                abs(timing["seconds"] * 1000 / len(rows) - timing["ms_per_sample"]) < .0001, "Invalid timing")
    expect(ev, peak_gib=max(x["peak_gib"] for x in latency.values()))
    with np.load(folder / "dev.npz", allow_pickle=False) as archive:
        ids, gold, z = archive["ids"], archive["gold"], archive["logits"]
    require(ids.shape == gold.shape == (len(rows),) and gold.dtype.kind in "iu" and z.dtype == np.float32,
            "Invalid score format")
    report.validate_score_arrays(ids, gold, z, rows, budgets)
    scores = {k: rank_scores(z[:, j], gold) for j, k in enumerate(budgets)}
    costs = history(t, scores[spec["selection_budget"]], spec, seed)
    require(costs == paired.setdefault(("cost", neutral, seed, spec["single"], bool(spec["joint_budgets"])), costs),
            "Mismatched layer-token cost")
    return scores, dict(**common, sha256=hashes, chosen=t["chosen"], train_tokens=nt,
                        layer_tokens=t["layer_tokens"], train_seconds=t["total_seconds"],
                        train_peak_gib=t["peak_gib"], eval_peak_gib=ev["peak_gib"], latency=latency,
                        hyperparameters=c["hyperparameters"], source_sha256=c["source_sha256"],
                        eval_gpu=ev["environment"]["visible_devices_env"])


def comparisons(arms):
    pairs = {}
    for a in arms:
        k = ARMS[a]["selection_budget"]
        if k == 3:
            pairs[a, 3, a, 1] = None
        controls = ["B0"]
        if k == 3:
            controls.append("E0")
        if a.endswith("L"):
            controls.append(a[:-1])
        controls.extend({"R2B": ["R2A"], "R2BL": ["R2AL"], "R2C": ["R1A", "R2B"],
                         "R2CC": ["R1B", "R2B"], "R2D": ["R1AL", "R2C", "R2BL"],
                         "R2DC": ["R1BL", "R2CC", "R2BL"]}.get(a, []))
        for b in controls:
            if b in arms and a != b:
                pairs[a, k, b, ARMS[b]["selection_budget"]] = None
    return list(pairs)


def render(s):
    seeds = s["seeds"]
    protocol = s["protocol"]
    lines = [f"# 选项判别实验 · {s['run_id']} · dev", "",
             f"{s['n']} 题，{s['stems']} 个题干组。种子按 {', '.join(map(str, seeds))} 排列。"
             f"统一微批比例 {protocol['micro_scale']}，确定性算法 {protocol['precision']['deterministic']}。"
             "每个种子训练 801 次更新，按开发集正确数、较低 NLL、较早轮次选权重。"
             "单遍按 K1 选，循环按 K3 选。表中分数均来自独立重载。", ""]

    def table(title, header, rows):
        lines.extend(["## " + title, "", "| " + " | ".join(header.split()) + " |",
                      "|" + "---|" * len(header.split())])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    metrics, costs = [], []
    for a in s["arms"]:
        for k, m in s["metrics"][a].items():
            metrics.append([a, k, " / ".join(map(str, m["correct_each"])), f"{m['pct']:.3f}",
                            f"{m['top2_pct']:.3f}", f"{m['nll']:.5f}", f"{m['brier']:.5f}",
                            f"{m['ms_per_sample']:.4f}"])
        for r in s["resources"][a]:
            costs.append([a, r["seed"], r["params"], r["new_params"], r["chosen"], r["layer_tokens"],
                          r["train_seconds"], r["train_peak_gib"], r["eval_peak_gib"]])
    table("各预算均值", "组 K 各种子答对数 准确率% Top2% NLL Brier 毫秒/题", metrics)
    table("配对比较", "比较 Δpp 95%区间 各种子Δpp 改对 改错 换答 换答率% ΔNLL ΔBrier",
          [[label, f"{m['pp']:+.4f}", str(m["ci95"]), " / ".join(map(str, m["each"])),
            sum(m["fixed"]), sum(m["spoiled"]), m["changed"], m["answer_change_rate"],
            f"{m['delta_nll']:+.5f}", f"{m['delta_brier']:+.5f}"] for label, m in s["paired"].items()])
    lines.extend(["差值为左组减右组。改对、改错和换答按题号与种子累计。先按题对种子差求均值，"
                  "再按题干组配对 bootstrap 10,000 次（种子 62194）。区间只反映题干抽样，"
                  "未针对多项探索比较校正。单种子仅供筛选。Top2 同分按 ABCD 顺序。", ""])
    table("每次训练和独立评测", "组 种子 参数 新增参数 选中轮 训练层token 训练秒 训练峰值GiB 评测峰值GiB", costs)
    lines.append("层 token 含右填充，联合预算按各次独立前向累加。秒数仅含训练更新。"
                 "延迟按每个预算独立前向计时，训练与计时所用卡可在原始配置和评测文件复核。")
    return "\n".join(lines) + "\n"


def build(run_id, arms, seeds, output_dir, base_dir=ROOT):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id), "Unsafe run ID")
    require(arms and len(set(arms)) == len(arms) and set(arms) <= ARMS.keys(), "Invalid arms")
    require(seeds and len(set(seeds)) == len(seeds) and min(seeds) >= 0, "Invalid seeds")
    rows = report.index_rows("dev")
    require(len(rows) == 1562, "Incomplete dev index")
    groups = np.array([r["stem_group"] for r in rows])
    files = read(report.HERE.parent / "repo.json")["Data"]["Files"]
    facts = dict(model={f["Path"]: f["Sha256"] for f in files}, manifest=manifest(sha(report.INDEX)))
    paired, checks, scores, resources, metrics = {}, {}, {}, {}, {}
    for arm in arms:
        resources[arm], scores[arm], metrics[arm] = [], {}, {}
        for seed in seeds:
            folder = Path(base_dir) / run_id / arm / f"s{seed}"
            try:
                item, cost = load(folder, arm, seed, run_id, rows, facts, checks)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{folder} {exc}") from exc
            resources[arm].append(cost)
            for k, value in item.items():
                scores[arm].setdefault(k, []).append(value)
        for k, ss in scores[arm].items():
            ranks = np.stack([x["rank"] for x in ss])
            metrics[arm][str(k)] = dict(n=len(rows), correct_each=(ranks == 1).sum(1).tolist(),
                pct=float((ranks == 1).mean() * 100), top2_pct=float((ranks <= 2).mean() * 100),
                nll=float(np.mean([x["nll"] for x in ss])), brier=float(np.mean([x["brier"] for x in ss])),
                ms_per_sample=float(np.mean([r["latency"][str(k)]["ms_per_sample"] for r in resources[arm]])))

    gold = np.array([row["answer"] for row in rows])
    for a, ka, b, kb in comparisons(arms):
        x, y = [np.stack([row["pred"] for row in scores[arm][k]]) for arm, k in ((a, ka), (b, kb))]
        result = report.paired_compare(x == gold, y == gold, groups, x, y)
        result["changed"] = int((x != y).sum())
        result["changed_each"] = (x != y).sum(1).tolist()
        for key in ("nll", "brier", "top2_pct"):
            result["delta_" + key] = metrics[a][str(ka)][key] - metrics[b][str(kb)][key]
        paired[f"{a}@K{ka} - {b}@K{kb}"] = result

    summary = dict(run_id=run_id, split="dev", arms=arms, seeds=seeds, n=len(rows), stems=len(set(groups)),
                   protocol=checks["protocol"], validation=facts, resources=resources, metrics=metrics,
                   paired=paired, report_sha256=sha(Path(__file__)))
    markdown = render(summary)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow("split id seed arm K gold pred correct gold_rank".split())
        for arm in arms:
            for k, values in scores[arm].items():
                for seed, value in zip(seeds, values):
                    for row, pred, rank in zip(rows, value["pred"], value["rank"]):
                        writer.writerow(["dev", row["example_id"], seed, arm, k, "ABCD"[row["answer"]],
                                         "ABCD"[pred], int(rank == 1), rank])
    with (out / "report.md").open("x", encoding="utf8") as fp:
        fp.write(markdown)
    write(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    build(**vars(args))
    print(args.output_dir / "report.md")
