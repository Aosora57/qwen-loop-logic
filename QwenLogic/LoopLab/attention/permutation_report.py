"""Read-only, single-seed dev audit of four cyclic orders. Print Markdown to stdout."""
import argparse
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import permutation as perm
from rank_audit import ROOT, read, report, require, sha
from analyze import paired

DEFAULT = ("B0", "R1A", "R2A", "R2B", "R2C", "R2D")
COMPARISONS = (("R2A", "B0"), ("R2B", "B0"), ("R2B", "R2A"), ("R2C", "R1A"), ("R2D", "R2C"))


def verify_mapping(data, ids, gold, groups, keep, original):
    for key, expected in (("ids", ids), ("gold", gold), ("groups", groups), ("keep", keep),
                          ("orders", perm.ORDERS)):
        require(data[key].dtype.kind == expected.dtype.kind and np.array_equal(data[key], expected),
                f"Incorrect {key}")
    z = data["position_logits"]
    require(z.shape == (len(ids), 4, 4) and z.dtype == np.float32 and np.isfinite(z).all(),
            "Invalid displayed scores")
    require(np.array_equal(z[:, 0], original), "ABCD differs from archived dev.npz")
    metrics, expected = perm.analyze(z, gold, keep)
    for key, values in expected.items():
        require(data[key].dtype.kind == values.dtype.kind and np.array_equal(data[key], values),
                f"Incorrect mapping: {key}")
    return metrics, expected


def diagnostics(metrics, data, gold, keep):
    # Compute the displayed argmax before mapping: ties go to the earliest displayed slot.
    logits = data["content_logits"][keep].astype(np.float64)
    pred = data["predicted_content"][keep]
    flips = np.stack([pred[:, i] != pred[:, j] for i, j in combinations(range(4), 2)], axis=1)
    top = np.sort(logits, axis=2)
    margins = top[:, :, -1] - top[:, :, -2]
    return dict(metrics=metrics, pred=pred, margins=margins, any_flip=flips.any(1),
                all_correct=(pred == gold[keep, None]).all(1), flip_pairs=flips.T,
                spread=np.ptp(logits, axis=1).max(1))


def load(source_run, run_id, arm, seed, index, excluded, keep):
    src = ROOT / source_run / arm / f"s{seed}"
    target = ROOT / run_id / arm / f"s{seed}"
    summary = read(target / "summary.json")
    cfg, ev = (read(src / f) for f in ("config.json", "eval_dev.json"))
    for item, run in ((summary, run_id), (cfg, source_run), (ev, source_run)):
        require((item["run_id"], item["arm"], item["seed"]) == (run, arm, seed)
                and not item.get("smoke") and not item.get("short"), "Run or checkpoint mismatch")
    budgets, k = cfg["budgets"], cfg["selection_budget"]
    require(budgets == ev["budgets"] and budgets in ([1], [1, 2, 3, 4])
            and k == summary["k"] == (1 if len(budgets) == 1 else 3), "Incorrect selection budget")
    require(summary["source_run"] == source_run and summary["original_exact"] is True
            and ev["split"] == summary["split"] == "dev" and summary["n_all"] == len(index) == ev["n"]
            and summary["orders"] == perm.NAMES and summary["excluded"] == len(excluded)
            and read(target / "excluded.json") == excluded, "Invalid split, order or exclusions")
    hashes = summary["source_sha256"]
    for name in ("config.json", "train.json", "eval_dev.json", "dev.npz"):
        require(hashes[name] == sha(src / name), f"Source checksum mismatch: {name}")
    require(hashes["eval_index.csv"] == ev["eval_index_sha256"] == sha(report.INDEX)
            and hashes["dev_zh.txt"] == sha(report.HERE.parent / "data/dev_zh.txt")
            and hashes["best.pt"] == ev["checkpoint_sha256"] and hashes["config.json"] == ev["config_sha256"]
            and summary["scores_sha256"] == sha(target / "dev.npz"), "Artifact checksum mismatch")
    ids = np.array([r["example_id"] for r in index])
    gold = np.array([r["answer"] for r in index])
    groups = np.array([r["stem_group"] for r in index])
    with np.load(src / "dev.npz", allow_pickle=False) as data:
        z = data["logits"]
        require(np.array_equal(data["ids"], ids) and np.array_equal(data["gold"], gold)
                and z.dtype == np.float32, "Invalid source IDs, gold or precision")
        report.validate_score_arrays(ids, gold, z, index, budgets)
        original = z[:, budgets.index(k)]
    with np.load(target / "dev.npz", allow_pickle=False) as archive:
        metrics, checked = verify_mapping(dict(archive), ids, gold, groups, keep, original)
    require(metrics == summary["metrics"], "Archived permutation metrics disagree with reconstructed values")
    return diagnostics(metrics, checked, gold, keep)


def intervals(results, groups):
    # paired() pools the first axis before resampling groups. Six rows of
    # Boolean flips therefore yield a single fractional difference per item.
    groups = np.unique(groups, return_inverse=True)[1]
    for a, b in COMPARISONS:
        if a in results and b in results:
            correct = paired(results[a]["all_correct"][None], results[b]["all_correct"][None], groups)
            flips = paired(results[a]["flip_pairs"], results[b]["flip_pairs"], groups)
            yield a, b, correct, flips


def render(source, run, seed, results, ids, groups, excluded, details=False):
    lines = [f"# 四序稳健性 · {source} → {run} · seed {seed}", "",
             f"开发集共 {len(ids)+excluded:,} 题，按统一规则排除 {excluded} 道风险题。"
             f"以下指标使用相同的 {len(ids):,} 题、{len(np.unique(groups)):,} 个题干。"
             "原序分数已在过滤前逐值核对。各序先选显示位置，最高分并列时取最靠前的位置，"
             "再映射回原选项内容。未做投票。", "",
             "## 准确率与内容翻转率（%）", "",
             "|组别|ABCD|BCDA|CDAB|DABC|四序均值|最差序|四序全对|六对翻转|任一翻转|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, r in results.items():
        m = r["metrics"]
        values = [m["per_order"][order]["accuracy_pct"] for order in perm.NAMES]
        values += [m[key] for key in ("mean_accuracy_pct", "worst_order_accuracy_pct", "all_correct_pct",
                                      "pairwise_flip_pct", "any_flip_pct")]
        lines.append(f"|{arm}|" + "".join(f"{v:.3f}|" for v in values))
    lines += ["", "最差序取四个整体准确率中的最小值。六对翻转率按题计算六个无序排列对中"
              "答案内容不同的比例，再对题目平均。任一翻转率统计至少一个排列对答案不同的题目。"]
    comparisons = list(intervals(results, groups))
    if comparisons:
        lines += ["", "## 配对差及 95% 区间（百分点）", "",
                  "按题干成组配对重采样 10,000 次，种子 62194。前者减后者，四序全对率越高越好，"
                  "六对翻转率越低越好。区间只反映题干抽样波动，未校正多重比较。", "",
                  "|前者|后者|四序全对差|95% 区间|六对翻转差|95% 区间|", "|---|---|---|---|---|---|"]
        for a, b, correct, flip in comparisons:
            lines.append(f"|{a}|{b}|{correct['pp']:+.4f}|{correct['ci95']}|{flip['pp']:+.4f}|{flip['ci95']}|")
    lines += ["", "## 位置分布与分数等变性", "",
              "位置占比合并四序，每题的正确项恰好在每个显示位置各出现一次。最高分并列按题次计。"
              "分数跨度取同题同内容四序最高与最低原始 logit 之差，再取四个选项的最大值。"
              "逐值一致指该题所有选项跨度均为零。", "",
              "|组别|选 A %|选 B %|选 C %|选 D %|最高分并列题次|逐值一致题数|最大跨度|",
              "|---|---|---|---|---|---|---|---|"]
    for arm, r in results.items():
        m = r["metrics"]
        pct = "".join(f"{v:.3f}|" for v in m["position_pct"])
        lines.append(f"|{arm}|{pct}{m['tied_max_count']}|{(r['spread']==0).sum()}|{r['spread'].max():.8g}|")
    lines += ["", "## 翻转题分差", "",
              "分差为同一排列下第一名减第二名的原始 logit。每题最小分差取四序最小值。"
              "同分翻转题至少一序最高分打平，其中跨度为零的题目可由显示位置的破平规则解释。", "",
              "|组别|翻转题|含打平|跨度为零|原序分差中位|最小分差 P10 / P50 / P90|未翻转题最小分差中位|",
              "|---|---|---|---|---|---|---|"]
    for arm, r in results.items():
        flip = r["any_flip"]
        smallest = r["margins"].min(1)
        stable = f"{np.median(smallest[~flip]):.6g}" if (~flip).any() else "—"
        original = f"{np.median(r['margins'][flip,0]):.6g}" if flip.any() else "—"
        q = " / ".join(f"{v:.6g}" for v in np.quantile(smallest[flip], [.1,.5,.9])) if flip.any() else "—"
        lines.append(f"|{arm}|{flip.sum()}|{(smallest[flip]==0).sum()}|{(r['spread'][flip]==0).sum()}|"
                     f"{original}|{q}|{stable}|")
    if details:
        lines += ["", "## 翻转题明细", "", "预测按 ABCD、BCDA、CDAB、DABC 顺序列出，字母表示原选项内容。", "",
                  "|组别|题号|预测|ABCD 分差|BCDA 分差|CDAB 分差|DABC 分差|最大跨度|",
                  "|---|---|---|---|---|---|---|---|"]
        for arm, r in results.items():
            for i in np.flatnonzero(r["any_flip"]):
                pred = "".join(perm.LETTERS[j] for j in r["pred"][i])
                gaps = "".join(f"{gap:.8g}|" for gap in r["margins"][i])
                lines.append(f"|{arm}|{ids[i]}|{pred}|{gaps}{r['spread'][i]:.8g}|")
    return "\n".join(lines)


def build(source, run, arms, seed, details=False):
    require(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s) for s in (source, run, *arms))
            and source != run and 0 <= seed < 2**32 and len(arms) == len(set(arms)) > 0, "Invalid run or arms")
    index = report.index_rows("dev")
    excluded = perm.exclusions(perm.dev_rows())
    require(len(index) == 1562 and len(excluded) == 74, "Unexpected risk filter")
    ids = np.array([row["example_id"] for row in index])
    groups = np.array([row["stem_group"] for row in index])
    keep = np.array([i not in excluded for i in ids])
    results = {}
    for arm in arms:
        try:
            results[arm] = load(source, run, arm, seed, index, excluded, keep)
        except (ValueError, KeyError, OSError) as err:
            raise ValueError(f"{arm}: {err}") from err
    return render(source, run, seed, results, ids[keep], groups[keep], len(excluded), details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="decision01")
    parser.add_argument("--run-id", default="permdecision01")
    parser.add_argument("--arms", nargs="+", default=DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print(build(args.source_run, args.run_id, args.arms, args.seed, args.details))


if __name__ == "__main__":
    main()
