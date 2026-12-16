"""Read-only, post-hoc S4 retention analysis. Print one dev comparison per seed."""
import argparse
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transfer_report as tr

ARMS = tuple(a for a in tr.ARMS if a.startswith("S4"))
J = "S4J"
TRIO = (J, "S4U", "S4A")
STATES = ("双错", "改对", "改错", "双对")


def state(scores):
    """Encode correctness at K1 and K3 as two bits, high bit first."""
    return 2 * (scores[1]["rank"] == 1) + (scores[3]["rank"] == 1)


def transition(base, arm):
    """Rows are control states, columns are candidate states, each question enters once."""
    matrix = np.bincount(4 * base + arm, minlength=16).reshape(4, 4)
    fixed, spoiled = matrix[:, 1].sum(), matrix[:, 2].sum()
    old_fix, old_spoil = matrix[1].sum(), matrix[2].sum()
    net = fixed - spoiled - (old_fix - old_spoil)
    d1 = int((arm >= 2).sum() - (base >= 2).sum())
    d3 = int((arm % 2).sum() - (base % 2).sum())
    tr.check(net == d3 - d1 and matrix.sum() == len(base), "Transition accounting mismatch")
    return matrix, [matrix[1,1], old_fix-matrix[1,1], fixed-matrix[1,1],
                    matrix[2,2], old_spoil-matrix[2,2], spoiled-matrix[2,2], d1, d3, net]


def cohorts(scores, arms):
    hits = np.stack([scores[a][1]["rank"] == 1 for a in arms])
    high = np.stack([scores[a][1]["confidence"] >= .8 for a in arms])
    return (("共同高置信对", (hits & high).all(0), True),
            ("共同对", hits.all(0), True),
            ("共同错", (~hits).all(0), False))


def conditional(base, arm, groups, mask, shallow_correct):
    """The event is a reversal on shallow hits and a correction on shallow misses."""
    n = int(mask.sum())
    tr.check(all(((s[mask] >= 2) == shallow_correct).all() for s in (base, arm)), "Not a common set")
    if not n:
        return [0, 0, "—", "—", "—", "—", "—", "—"]
    x, y = (s[mask] % 2 for s in (base, arm))
    event_j, event_a = (1-x, 1-y) if shallow_correct else (x, y)
    difference = event_a - event_j
    ci = tr.verify.intervals(difference[None], groups[mask])[0] if difference.any() else [0., 0.]
    return [n, len(np.unique(groups[mask])), x.sum(), y.sum(), f"{100*event_j.mean():.3f}",
            f"{100*event_a.mean():.3f}", f"{100*difference.mean():+.3f}", ci]


def render_seed(seed, scores, groups):
    states = {arm: state(v) for arm, v in scores.items()}
    base = states[J]
    lines = [f"## 种子 {seed}", ""]

    def table(title, header, rows):
        lines.extend(["### " + title, "", "|" + header.replace(" ", "|") + "|",
                      "|" + "---|"*len(header.split())])
        lines.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
        lines.append("")

    summary, moves, detail = [], [], []
    for arm, s in states.items():
        counts = np.bincount(s, minlength=4)
        summary.append([arm, (s >= 2).sum(), (s % 2).sum(), counts[1], counts[2], counts[1]-counts[2]])
        if arm != J:
            matrix, stats = transition(base, s)
            moves.append([arm, *stats])
            detail.extend([arm, name, *row] for name, row in zip(STATES, matrix))
    table(f"全量 dev · {len(groups)} 题", "组 K1对 K3对 浅错深对 浅对深错 K3净增", summary)
    table("同一题的改对与改错如何变化", "组 留存改对 丢失改对 新增改对 留存改错 丢掉改错 新增改错 ΔK1对 ΔK3对 Δ净增", moves)
    lines.extend(["留存、丢失、新增分别表示两组都有、仅 S4J 有、仅比较组有的事件。"
                  "Δ净增 = ΔK3 对题数 − ΔK1 对题数，差值均按比较组减 S4J。", ""])
    all_masks = cohorts(scores, scores)
    title_all = "三组共同题集" if len(scores) == 3 else "五组共同题集"
    for common, title in ((True, title_all), (False, "各组与 S4J 的两两共同题集")):
        rows = []
        for arm in scores:
            if arm == J:
                continue
            for name, mask, hit in all_masks if common else cohorts(scores, [J, arm]):
                rows.append([arm, name, "改错" if hit else "改对",
                             *conditional(base, states[arm], groups, mask, hit)])
        table(title, "组 K1条件 事件 题数 题干组 S4J深对 本组深对 S4J率% 本组率% Δ率pp 95%区间", rows)
    table("全量转移 · 行为 S4J 状态，列为比较组状态", "组 S4J 双错 改对 改错 双对", detail)
    lines.extend(["双错、改对、改错、双对依次表示 K1/K3 的错错、错对、对错、对对。"
                  "例如 S4J 改对后转为双对，意味着 K1 已经答对且 K3 保持正确。"
                  "若转为双错，则 K1 仍错且 K3 丢失了原来的正确答案。", ""])
    return lines


def direct(deltas, groups):
    """Paired effects in [seed, question]. Each resampled stem carries every seed."""
    for label, d in (("K1", deltas[1]), ("K3", deltas[3]), ("净纠错", deltas[3] - deltas[1])):
        yield label, d.sum(1).tolist(), 100*d.mean(), tr.verify.intervals(d, groups)[0]


def trio_report(hits, histories, groups):
    seeds = list(hits)
    subsets = [("全部", seeds)]
    if 42 in seeds and len(seeds) > 1:
        subsets.append(("筛选", [42]))
    replication = [i for i in (43, 44) if i in seeds]
    if replication and set(replication) != set(seeds):
        subsets.append(("复验", replication))
    lines = ["## 三组直接配对 · 全量 dev", "",
             "种子 42 用于筛选，43 和 44 单列复验。净纠错为 K3 正确数减 K1 正确数。"
             "每题先对同种子两组之差取种子均值，再按题干组配对重采样 10,000 次。"
             "各行按所列种子顺序给出正确数差或净纠错数差。区间未计入训练随机性。", "",
             "|范围|种子|比较|指标|各种子题数差|平均差pp|95%区间|", "|---|---|---|---|---|---|---|"]
    for name, chosen in subsets:
        for a, b in (("S4A","S4U"), ("S4A",J), ("S4U",J)):
            deltas = {k: np.stack([hits[i][a][k] - hits[i][b][k] for i in chosen]) for k in (1, 3)}
            for label, counts, pp, ci in direct(deltas, groups):
                lines.append(f"|{name}|{chosen}|{a} − {b}|{label}|{counts}|{pp:+.4f}|{ci}|")
    lines.extend(["", "## 固定训练轮次 · K3 开发集诊断", "",
                  "读取训练日志中第 2、3 轮的开发集记录，仅用于检查结果随训练轮次的变化。"
                  "上面的正式配对仍使用各组按原规则选中并独立重载的权重。", "",
                  "|种子|组|训练轮次|K3正确数|NLL|Brier|", "|---|---|---|---|---|---|"])
    for i in seeds:
        for a in TRIO:
            for row in histories[i][a][1:3]:
                d = row["dev"]
                lines.append(f"|{i}|{a}|{row['epoch']}|{d['correct']}|{d['nll']:.6f}|{d['brier']:.6f}|")
    return lines + [""]


def build(run_id, seeds, base_dir=tr.ROOT, arms=ARMS):
    tr.check(len(set(arms)) == len(arms) and set(arms) in (set(ARMS), set(TRIO)), "Invalid arms")
    arms = TRIO if len(arms) == 3 else ARMS
    tr.check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id), "Invalid run ID")
    tr.check(seeds and min(seeds) >= 0 and len(set(seeds)) == len(seeds), "Invalid seeds")
    rows = tr.dr.report.index_rows("dev")
    tr.check(len({r["example_id"] for r in rows}) == len(rows) == 1562, "Invalid dev index")
    groups = np.array([r["stem_group"] for r in rows])
    lines = [f"# S4 浅轮正确集复核 · `{run_id}`", "",
             "这是按开发集标签事后筛选的条件分析。题集依赖模型预测与真值，不能用作推理时的标签路由，"
             "也不能把差异直接归因于训练机制。K1 与 K3 来自同一选中权重的独立前向。", "",
             "每个种子独立取交集。高置信要求参与交集的每组 K1 都答对且最大 softmax ≥ 0.8。"
             "共同对含共同高置信对。共同对上统计 K3 改错率，共同错上统计 K3 改对率，分母为该行题数。"
             "深对为 K3 正确题数。改错率下降或改对率上升表示改善，空集用 — 表示。", "",
             "区间为事件率差（比较组减 S4J，百分点），按条件集内题干组配对重采样 10,000 次，"
             "随机种子 62194。区间只描述题干抽样波动，未校正多重比较，不含训练随机性。", ""]
    shared, hits, histories = {}, {}, {}
    for seed in seeds:
        scores, histories[seed] = {}, {}
        for arm in arms:
            try:
                scores[arm], resource = tr.load(Path(base_dir)/run_id, arm, seed, rows, shared)
                histories[seed][arm] = resource["history"]
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"{arm} s{seed}: {exc}") from exc
        lines.extend(render_seed(seed, scores, groups))
        if arms == TRIO:
            hits[seed] = {a: {k: (scores[a][k]["rank"] == 1).astype(int) for k in (1,3)} for a in arms}
    if arms == TRIO:
        lines.extend(trio_report(hits, histories, groups))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="transfer01")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS, help="All five or S4J S4U S4A")
    print(build(**vars(parser.parse_args())))
