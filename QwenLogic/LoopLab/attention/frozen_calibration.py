"""Read-only grouped five-fold temperature diagnostics on saved dev logits."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_decision import strategy
from frozen_report import PLAN, ROOT, INDEX, check, match, read, digest, rank, check_arrays

RNG_SEED = 62194


def split_groups(groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    check(len(unique) >= 5, "Need at least five stem groups")
    folds = np.empty(len(unique), dtype=int)
    folds[np.random.default_rng(RNG_SEED).permutation(len(unique))] = np.arange(len(unique)) % 5
    return folds[inverse]


def fit_inverse(z, y):
    """Convex NLL as a function of inverse temperature. Solve dNLL/db = 0."""
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    target = z[np.arange(len(z)), y].sum()

    def slope(beta):
        weights = np.exp(z * beta)
        return ((weights * z).sum(1) / weights.sum(1)).sum() - target

    low, high = .01, 10.
    if not z.any():
        return 1.
    if slope(low) >= 0:
        return low
    if slope(high) <= 0:
        return high
    for _ in range(42):
        mid = (low + high) / 2
        if slope(mid) > 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def crossfit(z, gold, folds):
    check(z.shape == (len(gold), 4) and np.isfinite(z).all(), "Invalid scores")
    check(np.array_equal(np.unique(folds), np.arange(5)), "Expected five folds")
    out = np.empty_like(z, dtype=float)
    temperatures = []
    for fold in range(5):
        held = folds == fold
        beta = fit_inverse(z[~held], gold[~held])
        out[held] = z[held].astype(float) * beta
        temperatures.append(1 / beta)
    check(np.array_equal(z.argmax(1), out.argmax(1)), "Temperature changed a prediction")
    return out, temperatures


def measure(z, gold, folds, before):
    calibrated, temps = crossfit(z, gold, folds)
    after = rank.rank_scores(calibrated, gold)
    return [np.mean(before["rank"] == 1), before["nll"].mean(), before["brier"].mean(),
            after["nll"].mean(), after["brier"].mean(), min(temps), max(temps)]


def dev_index():
    rows = rank.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    check(len(rows) == len(set(ids)) == 1562, "Invalid index")
    gold = np.array([r["answer"] for r in rows])
    groups = np.array([r["stem_group"] for r in rows])
    return rows, ids, gold, groups, split_groups(groups)


def decision(source, tag):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag), "Invalid tag")
    root = ROOT / source
    summary = read(root / "reports" / tag / "summary.json")
    rows, ids, gold, groups, folds = dev_index()
    match(summary, run_id=source, split="dev", n=len(rows), stems=len(set(groups)))
    match(summary["validation"]["manifest"], eval_index_sha256=digest(INDEX))
    arms, seeds = summary["arms"], summary["seeds"]
    check("B0" in arms and len(set(arms)) == len(arms) and len(set(seeds)) == len(seeds) > 0
          and all(type(s) is int and s >= 0 for s in seeds), "Invalid matched selection")
    results = {}
    for arm in arms:
        spec = strategy(arm)
        budgets, k = spec["budgets"], spec["selection_budget"]
        samples = []
        for seed, resource in zip(seeds, summary["resources"][arm], strict=True):
            folder = root / arm / f"s{seed}"
            match(resource, arm=arm, seed=seed, run_id=source)
            for filename in ("config.json", "dev.npz"):
                check(digest(folder / filename) == resource["sha256"][filename], f"Changed {folder / filename}")
            match(read(folder / "config.json"), run_id=source, arm=arm, seed=seed, smoke=False, short=False,
                  selection_budget=k, budgets=budgets)
            with np.load(folder / "dev.npz", allow_pickle=False) as data:
                z = data["logits"]
                check(np.array_equal(data["ids"], ids) and np.array_equal(data["gold"], gold)
                      and z.shape == (len(rows), len(budgets), 4) and np.isfinite(z).all(), str(folder))
            x = z[:, budgets.index(k)]
            samples.append(measure(x, gold, folds, rank.rank_scores(x, gold)))
        results[arm] = np.array(samples)
        m = summary["metrics"][arm][str(k)]
        np.testing.assert_allclose(results[arm][:, :3].mean(0), [m["pct"]/100, m["nll"], m["brier"]],
                                   rtol=0, atol=1e-10)
    return render(tag, source, seeds, results, np.bincount(folds), decision_mode=True)


def collect(run, source, seeds):
    rows, ids, gold, groups, folds = dev_index()
    results = {key: [] for key in PLAN}
    for seed in seeds:
        folder = ROOT / run / "B0" / f"s{seed}"
        base = ROOT / source / "B0" / f"s{seed}" / "dev.npz"
        meta = read(folder / "summary.json")
        match(meta, seed=seed, run_id=run, source_run=source, arm="B0", split="dev",
              index_sha256=digest(INDEX), exact_k1_replay=True, n=len(rows), stems=len(set(groups)))
        check(meta["source"]["sha256"]["dev.npz"] == digest(base), "Changed source scores")
        with np.load(base, allow_pickle=False) as raw, np.load(folder / "scores.npz", allow_pickle=False) as data:
            check(np.array_equal(raw["ids"], ids) and np.array_equal(raw["gold"], gold)
                  and raw["logits"].shape == (len(rows), 1, 4), "Invalid source dev")
            scores = check_arrays(data, ids, gold, groups, raw["logits"][:, 0])
            for key, z in zip(PLAN, data["logits"], strict=True):
                results[key].append(measure(z, gold, folds, scores[key]))
    return {key: np.array(v) for key, v in results.items()}, np.bincount(folds)


def render(run, source, seeds, results, counts, decision_mode=False):
    title = f"评分方案主预算温度校准 · {source}/{run}" if decision_mode else f"冻结窗口温度校准 · {run} 对 {source}"
    lines = [f"# {title}", "",
             "**事后 dev 交叉拟合诊断，不计为新正式成绩。** 权重已在同一开发集选轮，"
             "五折只隔离温度拟合与评分，不能消除开发集选择偏差。", "",
             f"种子 {' / '.join(map(str,seeds))}。按题干组排序后用 NumPy 种子 {RNG_SEED} 打乱，"
             f"依次轮流分入五折，题数 {' / '.join(map(str,counts))}。所有方案共享划分。"
             "每种子、每方案在其余四折最小化 NLL，二分拟合逆温度 β∈[0.01,10]，"
             "仅评分留出折。按题次合并，温度范围为所有种子和折的 T=1/β。"
             "每题 Top-1 预测均已核对不变。差值为校准后该方案减校准后 B0，负值更优。", "",
             "|方案|Top-1 %|原 NLL|原 Brier|校准 NLL|校准 Brier|ΔNLL|ΔBrier|T 范围|",
             "|---|---|---|---|---|---|---|---|---|"]
    base = results["B0"]
    for name, values in results.items():
        if decision_mode:
            name += f"@K{strategy(name)['selection_budget']}"
        m = values.mean(0)
        dn, db = (values[:, 3:5] - base[:, 3:5]).mean(0)
        lines.append(f"|{name}|{100*m[0]:.4f}|{m[1]:.6f}|{m[2]:.6f}|{m[3]:.6f}|{m[4]:.6f}|"
                     f"{dn:+.6f}|{db:+.6f}|{values[:,5].min():.4f}–{values[:,6].max():.4f}|")
    if decision_mode:
        if "R3A" in results or "R3B" in results:
            lines += ["", "## 逐种子比较 · 左组减右组", "",
                      "|比较|种子|原始 ΔNLL|原始 ΔBrier|校准后 ΔNLL|校准后 ΔBrier|", "|---|---|---|---|---|---|"]
            for a, b in (("R3A", "B0"), ("R3B", "B0"), ("R3B", "E0")):
                if a in results and b in results:
                    for seed, d in zip(seeds, results[a]-results[b]):
                        lines.append(f"|{a} − {b}|{seed}|{d[1]:+.6f}|{d[2]:+.6f}|{d[3]:+.6f}|{d[4]:+.6f}|")
        return "\n".join(lines)
    euler = results["w10_late_euler"]
    lines += ["", "## [15,24] Euler 与 B0 的逐种子比较", "",
              "|种子|原始 ΔNLL|校准后 ΔNLL|校准后 ΔBrier|", "|---|---|---|---|"]
    for seed, d in zip(seeds, euler-base):
        lines.append(f"|{seed}|{d[1]:+.6f}|{d[3]:+.6f}|{d[4]:+.6f}|")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="frozen01")
    parser.add_argument("--source-run", default="decision01")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decision-tag", help="按评分报告所列路线与种子校准主预算")
    mode.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    args = parser.parse_args()
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", v) for v in (args.run_id, args.source_run)), "Bad run")
    check(len(set(args.seeds)) == len(args.seeds) and min(args.seeds) >= 0, "Invalid seeds")
    if args.decision_tag is not None:
        print(decision(args.source_run, args.decision_tag))
    else:
        inputs = (args.run_id, args.source_run, args.seeds)
        print(render(*inputs, *collect(*inputs)))
