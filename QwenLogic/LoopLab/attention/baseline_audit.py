"""T0-A/B. Re-audit the historical dev checkpoints and decompose each paired change."""
import argparse
import csv
import io
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_audit as ranks
import verify_decision as verify
from decision_errors import verified
from verify_decision import ROOT, HERE, INDEX, check, digest, match

RUNS = {"decision01": ("B0", "E0", "R3B"), "transfer01": ("S4J", "S4U", "S4A"),
        "s601": ("S6E", "S6H", "S6M")}
ARMS = tuple(arm for names in RUNS.values() for arm in names)
SEEDS = (42, 43, 44)
BUDGETS = {a: 1 if a == "B0" else 2 if a.startswith("S6") else 3 for a in ARMS}
BITS = tuple(f"{i:03b}" for i in range(8))
PAIRS = (("low", "B0"), ("deep", "low"), ("deep", "B0"))


def raw(path, hashes, ids, gold, arm):
    """Use the exact dev archive accepted by the route-specific checkpoint auditor."""
    with np.load(io.BytesIO(verified(path, hashes["dev.npz"])), allow_pickle=False) as f:
        check(np.array_equal(f["ids"], ids) and f["gold"].dtype.kind in "iu"
              and np.array_equal(f["gold"], gold), "Dev alignment mismatch")
        z = f["logits"]
    count = 4 if BUDGETS[arm] == 3 else BUDGETS[arm]
    check(z.dtype == np.float32 and z.shape == (len(ids), count, 4) and np.isfinite(z).all(), "Invalid dev logits")
    return z[:, 0], z[:, BUDGETS[arm]-1]


def load():
    import momentum_report as momentum
    import specialize_report as special
    import transfer_report as transfer

    rows = ranks.report.index_rows("dev")
    ids = [row["example_id"] for row in rows]
    y, groups = [np.array([row[key] for row in rows], dtype=np.int64) for key in ("answer", "stem_group")]
    check(len(set(ids)) == len(rows) == 1562 and np.isin(y, range(4)).all(), "Dev index mismatch")
    shared, resources = {}, {a: [] for a in ARMS}
    _, anchor = momentum.references("frozen01", "decision01", 42, ids, y, groups, shared)
    low = np.empty((len(ARMS), len(SEEDS), len(rows), 4), np.float32)
    deep = np.empty_like(low)
    for j, seed in enumerate(SEEDS):
        for run, arms in RUNS.items():
            for arm in arms:
                try:
                    if run == "decision01":
                        rec, _ = special.reference(ROOT/run, arm, seed, ids, y, shared)
                    elif run == "transfer01":
                        _, rec = transfer.load(ROOT/run, arm, seed, rows, shared)
                    else:
                        _, rec = momentum.load(run, arm, seed, rows, shared, dict(source=resources["B0"][j]), anchor)
                    match(rec, run_id=run, seed=seed, arm=arm, eval_gpu=verify.GPU2, new_params=0)
                    folder = ROOT/run/arm/f"s{seed}"
                    match(verify.read(folder/"train.json"), selection_k=BUDGETS[arm])
                    i = ARMS.index(arm)
                    low[i, j], deep[i, j] = raw(folder/"dev.npz", rec["sha256"], ids, y, arm)
                    resources[arm].append(rec)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{run}/{arm}/s{seed} {exc}") from exc
    scores = dict(ids=np.array(ids), gold=y, groups=groups, seeds=np.array(SEEDS), arms=np.array(ARMS),
                  low=low, deep=deep)
    return scores, dict(resources=resources, protocol=shared["protocol"], validation=shared["validation"],
                        anchor_sha256=anchor["sha256"])


def combination(base, low, deep):
    return 4*base.astype(int) + 2*low.astype(int) + deep.astype(int)


def decompose(bits):
    b, l, d = bits >> 2, (bits >> 1) & 1, bits & 1
    check(np.array_equal(d-b, (l-b)+(d-l)), "Per-item change mismatch")
    counts = dict(zip(BITS, np.bincount(bits.ravel(), minlength=8).tolist()))
    recovery = counts["101"] - counts["110"]
    new = counts["001"] - counts["010"]
    added = counts["001"] + counts["011"]
    lost = counts["100"] + counts["110"]
    check(recovery+new == int((bits & 1).sum() - ((bits >> 1) & 1).sum()) and
          added-lost == int((bits & 1).sum() - (bits >> 2).sum()), "Decomposition identity failed")
    return dict(counts=counts, net_recovery=recovery, net_new=new, added=added, lost=lost,
                deep_minus_low=recovery+new, deep_minus_b0=added-lost)


def upper_bounds(b, l, d):
    def pct(mask):
        return float(100*mask.mean())
    return dict(b0_deep_pct=pct(b | d), low_deep_pct=pct(l | d), b0_low_pct=pct(b | l),
                all_pct=pct(b | l | d), b0_only=int((b & ~l & ~d).sum()), low_only=int((~b & l & ~d).sum()),
                deep_only=int((~b & ~l & d).sum()), neither=int((~b & ~l & ~d).sum()),
                b0_deep_overlap=int((b & d).sum()), deep_gain_over_b0_pp=pct(~b & d),
                deep_error_coverage=float((~b & d).sum()/(~b).sum()) if (~b).any() else None)


def paired(before, after, groups):
    result = ranks.transitions(before, after)
    diff = (after["rank"] == 1).astype(int) - (before["rank"] == 1)
    result.update(ci95=verify.intervals(np.atleast_2d(diff), groups)[0],
                  net=int(diff.sum()), delta_mean_rank=float((after["rank"]-before["rank"]).mean()),
                  same_pct=float(100*np.mean(before["pred"] == after["pred"])))
    return result


def stability(base, low, deep):
    result = {}
    for name, item in (("low", low), ("deep", deep)):
        pred = item["pred"]
        result[name] = dict(unanimous_pct=float(100*np.all(pred == pred[:1], axis=0).mean()),
                            correct_seed_counts=np.bincount((item["rank"] == 1).sum(0), minlength=4).tolist())
    for name, ref in (("B0", base), ("low", low)):
        net = (deep["rank"] == 1).astype(int) - (ref["rank"] == 1)
        sums = net.sum(1)
        result["deep-"+name] = dict(net_each=sums.tolist(), positive=int((sums > 0).sum()),
            fixed_seed_counts=np.bincount((net > 0).sum(0), minlength=4).tolist(),
            spoiled_seed_counts=np.bincount((net < 0).sum(0), minlength=4).tolist(),
            opposite=int(((net.max(0) > 0) & (net.min(0) < 0)).sum()))
    return result


def analyze(data):
    y, groups = data["gold"], data["groups"]
    check(np.array_equal(data["seeds"], SEEDS) and np.array_equal(data["arms"], ARMS)
          and np.array_equal(data["low"][0], data["deep"][0]), "Wrong axes or inconsistent B0")
    stats, by_arm = {k: {} for k in ("metrics", "comparisons", "decomposition", "oracle", "stability")}, {}
    for i, arm in enumerate(ARMS):
        endpoints = {k: ranks.stack([ranks.rank_scores(z, y) for z in data[k][i]]) for k in ("low", "deep")}
        by_arm[arm] = endpoints
        base = by_arm["B0"]["deep"]
        stats["stability"][arm] = stability(base, **endpoints)
        for name in ("metrics", "comparisons", "decomposition", "oracle"):
            stats[name][arm] = {}
        for label, sel in [(str(seed), j) for j, seed in enumerate(SEEDS)] + [("all", slice(None))]:
            points = {p: {k: v[sel] for k, v in item.items()} for p, item in dict(B0=base, **endpoints).items()}
            m = {p: dict(ranks.metrics(points[p]), correct=int((points[p]["rank"] == 1).sum())) for p in endpoints}
            stats["metrics"][arm][label] = m
            if arm == "B0":
                continue
            b, l, d = [points[p]["rank"] == 1 for p in ("B0", "low", "deep")]
            stats["comparisons"][arm][label] = {a+"-"+r: paired(points[r], points[a], groups) for a, r in PAIRS}
            stats["decomposition"][arm][label] = decompose(combination(b, l, d))
            stats["oracle"][arm][label] = upper_bounds(b, l, d)
    return stats, by_arm


def render(s):
    q = s["comparisons"]["S6H"]["all"]
    lines = ["# T0-A/B · 单遍起点与追加计算", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组，固定种子 42、43、44。"
             "B 为同种子独立 B0，L 为本路线 K1，D 为本路线主预算。十层循环用 K3，S6 四层窗口用 K2。"
             "S6 只按 K2 训练，K1 未直接监督。不同模型的 K1 差异不能证明同一权重发生遗忘。", "",
             f"S6H 三种子共 {s['n']*3} 题次。L 相对 B 改对 {q['low-B0']['fixed']}，改错 {q['low-B0']['spoiled']}，"
             f"净变化 {q['low-B0']['net']:+d}。D 相对 L 净变化 {q['deep-low']['net']:+d}，"
             f"D 相对 B 净变化 {q['deep-B0']['net']:+d}。", "",
             "逐题核对 D−B = (L−B) + (D−L)。合计以题次计数，每题先取种子平均差，"
             "再按题干组配对有放回抽样 10,000 次（62194），取准确率差的 95% 百分位区间。"
             "逐种子区间仅使用该种子。区间仅反映题干抽样，未校正多重比较。开发集参与选轮与路线筛选。", ""]

    def table(title, header, rows):
        lines.extend(["## "+title, "", "| "+" | ".join(header.split())+" |", "|"+"---|"*len(header.split())])
        lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
        lines.append("")

    def pairs():
        for a, values in s["comparisons"].items():
            for seed, comparisons in values.items():
                for key, p in comparisons.items():
                    yield [a, seed, {"low-B0": "L−B", "deep-low": "D−L", "deep-B0": "D−B"}[key], p["fixed"],
                           p["spoiled"], p["net"], f"{p['delta_pp']:+.4f}", p["ci95"], f"{p['same_pct']:.3f}",
                           p["rank_better"], p["rank_worse"], f"{p['delta_mean_rank']:+.4f}"]
    header = "组 种子 比较 改对 改错 净增 差pp 95%区间 同答率% 排名上升 下降 平均排名差"
    table("主终点与配对分解", header, (r for r in pairs() if r[1] == "all"))
    lines.extend(["八状态按 B、L、D 的顺序编码，1 表示正确。净恢复为 101−110，净新增为 001−010，两项之和为 D−L。"
                  "总新增为 001+011，总丢失为 100+110，两项之差为 D−B。", ""])
    table("八状态题次", "组 种子 "+" ".join(BITS)+" 净恢复 净新增 总新增 总丢失",
          ([a, seed, *v["counts"].values(), v["net_recovery"], v["net_new"], v["added"], v["lost"]]
           for a, items in s["decomposition"].items() for seed, v in items.items()))
    table("逐种子配对分解", header, (r for r in pairs() if r[1] != "all"))
    table("准确率与概率质量", "组 种子 预算 正确数 准确率% 平均正解排名 NLL Brier 最大概率% ECE百分点",
          ([a, seed, "K1" if key == "low" else "K"+str(BUDGETS[a]), m["correct"], f"{100*m['top1']:.4f}",
            f"{m['mean_rank']:.4f}", f"{m['nll']:.6f}", f"{m['brier']:.6f}", f"{100*m['confidence']:.4f}",
            f"{100*m['ece10']:.4f}"] for a, items in s["metrics"].items() for seed, points in items.items()
           for key, m in points.items() if a != "B0" or key == "low"))
    lines.extend(["排名从 1 开始，同分按 A 到 D 排序，平均排名差为负表示改善。"
                  "ECE 按最大选项概率分十个等宽箱，合计时合并所有种子题次后计算。", ""])
    table("Oracle 上界与互补", "组 种子 B∨D% L∨D% B∨L∨D% 仅B对 仅L对 仅D对 全错",
          ([a, seed, *(f"{m[k]:.4f}" for k in ("b0_deep_pct", "low_deep_pct", "all_pct")),
            m["b0_only"], m["low_only"], m["deep_only"], m["neither"]]
           for a, items in s["oracle"].items() for seed, m in items.items()))
    lines.extend(["Oracle 只表示同一种子、同一题上至少一方命中的离线上限，不能用作推理策略或逻辑推理过程的证据。", ""])
    table("跨种子稳定性", "组 L三次同答% D三次同答% 比较 净增42/43/44 正增种子数 改对≥2 改对3 改错≥2 改错3 方向相反",
          ([a, f"{v['low']['unanimous_pct']:.3f}", f"{v['deep']['unanimous_pct']:.3f}", label, p["net_each"],
            p["positive"], *[n for k in ("fixed_seed_counts", "spoiled_seed_counts") for n in (sum(p[k][2:]), p[k][3])],
            p["opposite"]] for a, v in s["stability"].items() if a != "B0"
           for label, p in (("D−B", v["deep-B0"]), ("D−L", v["deep-low"]))))
    lines.extend(["重复改对、改错按唯一题号计，方向相反指同一题在不同种子既改对过也改错过。", ""])

    def costs():
        for a, records in s["resources"].items():
            for rec in records:
                timings = rec["latency"]
                for k in sorted({1, BUDGETS[a]}):
                    m = timings[f"K{k}" if a.startswith("S6") else str(k)]
                    yield [a, rec["seed"], rec["chosen"], rec["params"], rec["layer_tokens"], rec["train_seconds"],
                           rec["train_peak_gib"], k, m["ms_per_sample"], f"{1000*m['seconds']/m['batch_count']:.4f}", m["peak_gib"]]
    table("资源与物理卡 2 评测耗时", "组 种子 选轮 参数 含填充层token 更新秒 训练峰值GiB K 毫秒/题 毫秒/批 评测峰值GiB", costs())
    lines.append("训练成本在两预算行重复展示，每组每种子只训练一次。峰值为框架分配显存。"
                 "各路线预算、训练目标和成本不同，跨路线差异不能单独归因于某个机制。")
    return "\n".join(lines)+"\n"


def export(out, run_id, data, facts):
    stats, points = analyze(data)
    summary = dict(run_id=run_id, split="dev", arms=list(ARMS), seeds=list(SEEDS), budgets=BUDGETS,
                   n=len(data["ids"]), stems=len(set(data["groups"])), **stats, **facts,
                   index_sha256=digest(INDEX), bootstrap=dict(repeats=10000, seed=62194, unit="stem_group"),
                   code_sha256={name: digest(HERE/name) for name in ("baseline_audit.py", "rank_audit.py",
                   "decision_errors.py", "verify_decision.py", "specialize_report.py", "transfer_report.py",
                   "momentum_report.py", "decision_report.py", "frozen_report.py", "baseline_preservation_plan.md")})
    md = render(summary)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    summary["scores_sha256"] = digest(out/"scores.npz")
    with (out/"predictions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow("split id group seed arm main_k gold b0 low deep b0_rank low_rank deep_rank BLD L-B D-L D-B".split())
        for a, values in points.items():
            pts = [points["B0"]["deep"], values["low"], values["deep"]]
            for j, seed in enumerate(SEEDS):
                for i, ident in enumerate(data["ids"]):
                    ranks_ = [int(p["rank"][j, i]) for p in pts]
                    b, l, d = [int(r == 1) for r in ranks_]
                    w.writerow(["dev", ident, data["groups"][i], seed, a, BUDGETS[a], "ABCD"[data["gold"][i]],
                                *["ABCD"[p["pred"][j, i]] for p in pts], *ranks_, f"{b}{l}{d}", l-b, d-l, d-b])
    with (out/"report.md").open("x", encoding="utf8") as f:
        f.write(md)
    summary["predictions_sha256"] = digest(out/"predictions.csv")
    summary["report_sha256"] = digest(out/"report.md")
    ranks.write(out/"summary.json", summary)
    return summary


def build(run_id):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) and run_id not in {*RUNS, "frozen01", "reference"},
          "Invalid audit run")
    out = ROOT/run_id/"reports/dev42-44"
    check(out.resolve() == out, "Refusing symlink")
    if out.exists():
        raise FileExistsError(out)
    export(out, run_id, *load())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="t0audit01")
    print(build(**vars(p.parse_args()))/"report.md")
