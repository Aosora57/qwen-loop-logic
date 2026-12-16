"""Compare selected dev checkpoints across S-stage protocols. CPU only, Markdown stdout."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import momentum_report as momentum
import specialize_report as special
import transfer_report as transfer
from verify_decision import ROOT, check, compare, match

SEEDS = (42, 43, 44)
RUNS = {"decision01": ("B0", "E0", "R3B"), "s1pilot01": ("S1A", "S1S"),
        "transfer01": ("S4J", "S4U", "S4A"), "s601": ("S6E", "S6H", "S6M")}
PRIMARY = {a: 1 if a == "B0" else 2 if a.startswith("S6") else 3 for arms in RUNS.values() for a in arms}


def load(seeds):
    check(seeds and list(seeds) == sorted(set(seeds)) and set(seeds) <= set(SEEDS), "Expected ordered unique seeds 42–44")
    missing = [f"{a}/s{seed}" for run, arms in RUNS.items() for a in arms for seed in seeds
               if not (ROOT/run/a/f"s{seed}"/"eval_dev.json").is_file()]
    check(not missing, "Incomplete dev evaluations: " + ", ".join(missing))
    rows = special.ranks.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    check(len(set(ids)) == len(rows) == 1562, "Incomplete dev index")
    y, groups = [np.array([r[key] for r in rows]) for key in ("answer", "stem_group")]
    shared = {}
    # The S6 implementation parity check uses s42 for every seed. Each
    # accuracy comparison below uses that seed's own independent B0.
    _, anchor = momentum.references("frozen01", "decision01", 42, ids, y, groups, shared)
    cells = {a: [] for a in PRIMARY}
    for seed in seeds:
        refs = {}
        for run, arms in RUNS.items():
            for arm in arms:
                try:
                    k = PRIMARY[arm]
                    if run == "decision01":
                        ref, scores = special.reference(ROOT/run, arm, seed, ids, y, shared)
                        refs[arm] = ref
                        low, main = scores["1"], scores[str(k)]
                    elif run == "s1pilot01":
                        ref, scores = special.specialized(ROOT/run, arm, seed, ids, y, shared, refs["B0"], refs["E0"])
                        low, main = scores["1"], scores[str(k)]
                    elif run == "transfer01":
                        scores, ref = transfer.load(ROOT/run, arm, seed, rows, shared)
                        low, main = scores[1], scores[k]
                    else:
                        scores, ref = momentum.load(run, arm, seed, rows, shared, dict(source=refs["B0"]), anchor)
                        low, main = scores["K1"], scores[f"K{k}"]
                    match(ref, seed=seed, arm=arm, run_id=run)
                    cells[arm].append(dict(pred=main["pred"], low=low["pred"], nll=float(np.mean(main["nll"])),
                                           brier=float(np.mean(main["brier"])), cost=ref["layer_tokens"]))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{arm} s{seed} {exc}") from exc
    return cells, y, groups


def analyze(cells, gold, groups, seeds):
    check(set(cells) == set(PRIMARY) and all(len(c) == len(seeds) for c in cells.values()), "Incomplete rectangle")
    base = np.stack([r["pred"] for r in cells["B0"]])
    later = [seeds.index(i) for i in (43, 44) if i in seeds]
    result = {}
    for arm, entries in cells.items():
        main, low = [np.stack([r[key] for r in entries]) for key in ("pred", "low")]
        check(main.shape == low.shape == (len(seeds), len(gold)) and
              np.isin([main, low], range(4)).all(), f"{arm} invalid predictions")
        m = dict(correct=(main == gold).sum(1).tolist(), pct=float(100*np.mean(main == gold)),
                 **{key: float(np.mean([r[key] for r in entries])) for key in ("nll", "brier", "cost")})
        if arm != "B0":
            m["b0"] = compare(main, base, gold, groups)
            m["self"] = compare(main, low, gold, groups)
            if len(later) == 2:
                m["later"] = compare(main[later], base[later], gold, groups)
        result[arm] = m
    return result


def render(cells, gold, groups, seeds):
    result = analyze(cells, gold, groups, seeds)
    def show(values):
        return " / ".join(map(str, values))

    lines = ["# S 阶段开发集结果汇总", "",
             f"同序开发集 {len(gold)} 题，{len(set(groups))} 个题干组，种子按 {show(seeds)} 排列。"
             "各路线使用预先指定的主预算选轮，分数来自独立重载。开发集也用于筛选路线，结果仅作探索性比较。"
             "训练目标、训练成本、活跃参数和推理预算不同，不能把跨路线差异归因于单项机制。", "",
             "| 路线 | 主预算 | 各种子正确数 | 平均正确数 | 准确率% | NLL | Brier | 平均训练层 token（百万） |",
             "|---|---|---|---|---|---|---|---|"]
    for a, m in result.items():
        lines.append(f"| {a} | K{PRIMARY[a]} | {show(m['correct'])} | {np.mean(m['correct']):.2f} | "
                     f"{m['pct']:.4f} | {m['nll']:.6f} | {m['brier']:.6f} | {m['cost']/1e6:.3f} |")
    lines += ["", "层 token 含填充，未计入 S1 附加投影和各路线反向计算的差异。"
              "改对、改错按种子从对照到主预算计数。先对同题各个种子的准确率差取平均，"
              "再按题干组配对重采样 10,000 次（62194），取 95% 百分位区间。"
              "区间只反映题干抽样，未校正多重比较。", ""]
    for key, name in (("b0", "主预算减独立 B0"), ("self", "主预算减同一权重 K1"),
                      ("later", "仅种子 43、44 的主预算减独立 B0")):
        if key == "later" and not {43, 44} <= set(seeds):
            continue
        lines += ["## "+name, "", "| 路线 | 改对 | 改错 | 各种子差pp | 均差pp | 95%区间 |",
                  "|---|---|---|---|---|---|"]
        for a, m in result.items():
            if key in m:
                p = m[key]
                lines.append(f"| {a} | {show(p['fixed'])} | {show(p['spoiled'])} | {show(p['each'])} | "
                             f"{p['pp']:+.4f} | {p['ci95']} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    selected = p.parse_args().seeds
    print(render(*load(selected), selected))
