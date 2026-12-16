"""CPU-only S1 fixed-epoch, paired budget and intervention diagnostics, Markdown stdout."""
import argparse
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_audit as ranks
import specialize_report as sr
from budget_effect import paired_ci
from decision_errors import verified
from verify_decision import ROOT, INDEX, check, check_history, digest, match, read, strategy

LOOPS = ("S1A", "S1S", "E0")
BASE = "B0@K1"


def load(run_id, tag, root=ROOT):
    safe = r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"
    check(re.fullmatch(safe, run_id) and re.fullmatch(safe, tag), "Bad run or report tag")
    s = read(root/run_id/"reports"/tag/"summary.json")
    match(s, run_id=run_id, arms=list(sr.ARMS), split="dev", report_sha256=digest(Path(sr.__file__)))
    source, seeds = s["source_run"], s["seeds"]
    check(re.fullmatch(safe, source) and source != run_id, "Bad source run")
    check(seeds and len(set(seeds)) == len(seeds) and all(type(k) is int and k >= 0 for k in seeds), "Bad seeds")
    match(s["validation"]["manifest"], eval_index_sha256=digest(INDEX))
    rows = ranks.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    y, groups = [np.array([r[k] for r in rows]) for k in ("answer", "stem_group")]
    check(len(set(ids)) == len(rows) == s["n"] == 1562 and len(set(groups)) == s["stems"], "Bad dev index")
    epochs, items = {}, {}

    def record(label, z, i):
        check(z.shape == (len(rows), 4) and z.dtype == np.float32, "Wrong score format")
        result = ranks.rank_scores(z, y)
        check((result["rank"] == 1).sum() == s["metrics"][label]["correct_each"][i], label+" count")
        items.setdefault(label, []).append(result)
        return result

    for arm in sr.ARMS:
        run = run_id if arm in sr.SLOTS else source
        epochs[arm] = []
        k = 1 if arm == "B0" else 3
        budgets = [1] if k == 1 else sr.K
        for i, (seed, ref) in enumerate(zip(seeds, s["resources"][arm], strict=True)):
            folder = root/run/arm/f"s{seed}"
            hashes = ref["sha256"]
            t, ev = [json.loads(verified(folder/name, hashes[name])) for name in ("train.json", "eval_dev.json")]
            for obj in (ref, t, ev):
                match(obj, run_id=run, arm=arm, seed=seed, deterministic=True)
            for obj in (t, ev):
                match(obj, checkpoint_sha256=hashes["best.pt"], config_sha256=hashes["config.json"])
            match(t, smoke=False, short=False, selection_k=k, chosen=ref["chosen"], updates=801)
            match(ev, split="dev", budgets=budgets, n=len(rows), eval_index_sha256=digest(INDEX))
            with np.load(io.BytesIO(verified(folder/"dev.npz", hashes["dev.npz"])), allow_pickle=False) as f:
                z = f["logits"]
                ranks.report.validate_score_arrays(f["ids"], f["gold"], z, rows, budgets)
            for budget in budgets:
                selected = record(f"{arm}@K{budget}", z[:, budget-1], i)
                if budget == k:
                    check_history(t, strategy("B0" if k == 1 else "E0"), seed,
                                  dict(rank=selected["rank"], nll=selected["nll"].mean(),
                                       brier=selected["brier"].mean()), len(y))
            epochs[arm].append([[d["correct"], d["nll"], d["brier"]] for d in (r["dev"] for r in t["history"])])
            if arm in sr.SLOTS:
                names = sr.INTERVENTIONS[arm]
                match(ev, repeat_exact=True, interventions=names, interventions_sha256=hashes["interventions.npz"],
                      train_sha256=hashes["train.json"], dev_sha256=hashes["dev.npz"])
                data = verified(folder/"interventions.npz", hashes["interventions.npz"])
                with np.load(io.BytesIO(data), allow_pickle=False) as f:
                    check(np.array_equal(f["ids"], ids) and np.array_equal(f["gold"], y)
                          and np.array_equal(f["repeat"], z[:, 2]), "Intervention alignment or repeat mismatch")
                    for name in names:
                        record(f"{arm}@K3/{name}", f[name], i)
    scores = {label: ranks.stack(values) for label, values in items.items()}
    for label, values in scores.items():
        for key in ("nll", "brier"):
            check(abs(values[key].mean()-s["metrics"][label][key]) < 1e-10, f"{label} {key}")
    return s, {a: np.array(v) for a, v in epochs.items()}, scores, groups


def contrasts(scores):
    def measures(label):
        v = scores[label]
        return np.stack([(v["rank"] == 1)*100., v["nll"], v["brier"]], axis=-1)

    deltas, gains = {}, {}
    for arm in LOOPS:
        low, high = measures(arm+"@K1"), measures(arm+"@K3")
        deltas[arm+" K1 − B0"] = low-measures(BASE)
        gains[arm] = high-low
        deltas[arm+" K3 − K1"] = gains[arm]
    for a, b in (("S1A", "S1S"), ("S1A", "E0"), ("S1S", "E0")):
        for k in (1, 3):
            deltas[f"{a} − {b}，K{k}"] = measures(f"{a}@K{k}")-measures(f"{b}@K{k}")
        deltas[f"{a} − {b}，增益差"] = gains[a]-gains[b]
    return deltas


def transitions(before, after):
    x, y = before["pred"], after["pred"]
    a, b = before["rank"] == 1, after["rank"] == 1
    return ((~a & b).sum(1), (a & ~b).sum(1), (x != y).sum(1), ((x != y) & ~a & ~b).sum(1))


def render(s, epochs, scores, groups):
    def show(seq):
        return " / ".join(map(str, seq))

    lines = [f"# S1 选轮与预算诊断 · {s['run_id']}", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组。种子顺序为 {show(s['seeds'])}。"
             "每组按 K3 开发集表现选轮，独立单遍 B0 按 K1 选轮。开发集参与选轮，以下仅作诊断。", "",
             "## 同一训练轮的 K3", "",
             "| 组 | 种子 | 选中轮 | 轮次 | 正确数或差值 | NLL 或差值 | Brier 或差值 |",
             "|---|---|---|---|---|---|---|"]
    for i, seed in enumerate(s["seeds"]):
        chosen = {a: s["resources"][a][i]["chosen"] for a in LOOPS}
        for ep in (2, 3, "各自选中"):
            values = {a: epochs[a][i, (chosen[a] if isinstance(ep, str) else ep)-1] for a in LOOPS}
            values["S1A − S1S"] = values["S1A"]-values["S1S"]
            for arm, (count, nll, brier) in values.items():
                lines.append(f"| {arm} | {seed} | {chosen.get(arm, '—')} | {ep} | {int(count)} | {nll:.6f} | {brier:.6f} |")
    lines += ["", "训练日志仅存各轮汇总，未选中轮无法计算逐题配对区间。下表均使用独立重载的选中权重。", "",
              "## 按题干配对的预算效应", "",
              "增益差为左组 (K3 − K1) 减右组 (K3 − K1)。正确数差按种子列出，"
              "准确率差单位为百分点，NLL 与 Brier 为负表示改善。逐题平均种子差，所有预算、模型和指标共同按题干组"
              "有放回重采样 10,000 次（62194），报告均值与 95% 百分位区间，仅反映题干抽样，未校正多重比较。", "",
              "| 比较 | Δ正确数 | Δ准确率 [95%] | ΔNLL [95%] | ΔBrier [95%] |", "|---|---|---|---|---|"]
    deltas = contrasts(scores)
    bounds = paired_ci(deltas, groups)
    for label, delta in deltas.items():
        counts = np.rint(delta[:, :, 0].sum(1)/100).astype(int)
        cells = [f"{m:+.6f} [{lo:+.6f}, {hi:+.6f}]" for m, (lo, hi) in zip(delta.mean((0, 1)), bounds[label])]
        lines.append(f"| {label} | {show(counts)} | " + " | ".join(cells) + " |")
    lines += ["", "## 逐题预测变化", "",
              "箭头为原预测到新预测。各计数按种子列出，换答包含双错换答。置信度取最大选项概率，"
              "正解概率取真实标签概率，均按种子和题次平均。关闭分支保留微调后的主干。", "",
              "| 变化 | 改对 | 改错 | 换答 | 双错换答 | 置信度% 前→后 | 正解概率% 前→后 |", "|---|---|---|---|---|---|---|"]
    pairs = [(a+"@K1", a+"@K3") for a in LOOPS]
    pairs.extend((label.split("/")[0], label) for label in scores if "/" in label)
    for before, after in pairs:
        x, y = scores[before], scores[after]
        cells = [show(counts) for counts in transitions(x, y)]
        cells += [f"{100*x[k].mean():.4f} → {100*y[k].mean():.4f}" for k in ("confidence", "gold_p")]
        lines.append(f"| {before} → {after} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="s1pilot01")
    p.add_argument("--tag", required=True)
    print(render(*load(**vars(p.parse_args()))))
