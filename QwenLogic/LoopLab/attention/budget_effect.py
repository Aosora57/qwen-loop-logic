"""Paired dev diagnostics for joint K1/K3 training. Read-only CPU, Markdown stdout."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_errors as de
from verify_decision import check_history, strategy


def effects(results, seeds):
    """Return contrast arrays [seed, example, accuracy pp / NLL / Brier]."""
    def data(arm, k):
        items = [results[arm, seed, k] for seed in seeds]
        return np.stack([np.column_stack([(r["rank"] == 1) * 100., r["nll"], r["brier"]]) for r in items])

    b = data("B0", 1)
    e1, e3 = data("E0", 1), data("E0", 3)
    r1, r3 = data("R3B", 1), data("R3B", 3)
    return {"R3B − E0，K1": r1-e1, "R3B − E0，K3": r3-e3,
            "两者增益之差": (r3-r1)-(e3-e1), "R3B K1 − B0": r1-b, "E0 K1 − B0": e1-b,
            "R3B K3 − K1": r3-r1, "E0 K3 − K1": e3-e1}


def paired_ci(deltas, groups):
    # Reduce seeds first. Resample the same stems for all contrasts and all metrics.
    _, idx, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    values = np.stack(list(deltas.values())).mean(axis=1).transpose(1, 0, 2)
    totals = np.zeros((len(sizes), *values.shape[1:]))
    np.add.at(totals, idx, values)
    rng = np.random.default_rng(62194)
    samples = np.empty((10000, *values.shape[1:]))
    for i in range(0, len(samples), 125):
        draw = rng.choice(len(sizes), size=(125, len(sizes)), replace=True)
        samples[i:i+125] = totals[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None, None]
    bounds = np.percentile(samples, [2.5, 97.5], axis=0)
    return dict(zip(deltas, bounds.transpose(1, 2, 0)))


def epoch_values(root, summary, results):
    n = summary["n"]
    values = {}
    for arm in ("E0", "R3B"):
        rows = []
        for seed, rec in zip(summary["seeds"], summary["resources"][arm], strict=True):
            train = json.loads(de.verified(root / arm / f"s{seed}" / "train.json", rec["sha256"]["train.json"]))
            de.require((train["run_id"], train["arm"], train["seed"], train["selection_k"], train["chosen"])
                       == (summary["run_id"], arm, seed, 3, rec["chosen"]), "Wrong training metadata")
            r = results[arm, seed, 3]
            check_history(train, strategy(arm), seed,
                          dict(rank=r["rank"], nll=r["nll"].mean(), brier=r["brier"].mean()), n)
            rows.append([[v["correct"], v["nll"], v["brier"]] for v in (h["dev"] for h in train["history"])])
        values[arm] = np.asarray(rows)
    return values


def render(run_id, tag):
    summary, results, _ = de.load(run_id, tag)
    de.require({"B0", "E0", "R3B"} <= set(summary["arms"]), "Requires B0, E0, R3B")
    seeds = summary["seeds"]
    data = de.verified(de.INDEX, summary["validation"]["manifest"]["eval_index_sha256"])
    groups = [r["stem_group"] for r in csv.DictReader(io.StringIO(data.decode())) if r["split"] == "dev"]
    de.require(all(groups) and len(groups) == summary["n"], "Wrong stem groups")
    epochs = epoch_values(de.ROOT / run_id, summary, results)
    deltas = effects(results, seeds)
    bounds = paired_ci(deltas, groups)

    def join(seq):
        return " / ".join(map(str, seq))

    def each(a):
        return " | ".join(join(f"{x:+.6f}" for x in col) for col in a.T)

    lines = [f"# 联合预算训练的开发集对照 · {run_id}/{tag}", "",
             f"{len(groups)} 题，{len(set(groups))} 个题干组。种子顺序为 {join(seeds)}。"
             + "；".join(f"{a} 选中轮 {join(r['chosen'] for r in summary['resources'][a])}"
                       for a in ("B0", "E0", "R3B")) + "。", "",
             "两者增益之差为 (R3B K3 − R3B K1) − (E0 K3 − E0 K1)。"
             "同一模型各预算来自同一选中轮。准确率差用百分点，NLL 和 Brier 差为负表示改善。"
             "先逐题平均种子差，再按题干组共同有放回重采样 10,000 次（62194），"
             "下列 95% 百分位区间只反映题干抽样，未校正多重比较。", "",
             "| 比较 | Δ准确率 [95%] | ΔNLL [95%] | ΔBrier [95%] |",
             "|---|---|---|---|"]
    for name, x in deltas.items():
        cells = [f"{m:+.6f} [{lo:+.6f}, {hi:+.6f}]" for m, (lo, hi) in zip(x.mean((0, 1)), bounds[name])]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "| 逐种子 | Δ正确数 | ΔNLL | ΔBrier |", "|---|---|---|---|"]
    for name, x in deltas.items():
        diff = np.rint(x[:, :, 0].sum(1)/100).astype(int)
        lines.append(f"| {name} | {join(diff)} | {each(x.mean(1)[:, 1:])} |")
    lines += ["", "## 固定训练轮次的 K3", "",
              "训练日志只保留各轮汇总，无法计算跨轮逐题配对区间。开发集同时用于选轮，以下仅用于诊断。", "",
              "| 各种子 | 正确数或差值 | NLL 或差值 | Brier 或差值 |", "|---|---|---|---|"]
    e, r = epochs["E0"], epochs["R3B"]
    for name, m in (("E0", e), ("R3B", r), ("R3B − E0", r-e)):
        for epoch, a in (("2", m[:, 1]), ("3", m[:, 2]), ("3 − 2", m[:, 2]-m[:, 1])):
            lines.append(f"| {name}，轮次 {epoch} | {join(a[:, 0].astype(int))} | {each(a[:, 1:])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="decision01")
    parser.add_argument("--tag", default="joint42-44")
    print(render(**vars(parser.parse_args())))
