"""Read a decision report and decompose dev losses. CPU only, Markdown to stdout."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1] / ".local/attention"
INDEX = LAB / "data/eval_index.csv"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"SHA-256 mismatch: {path}")
    return data


def scores(z, y):
    z = np.asarray(z, dtype=np.float64)
    order = np.argsort(-z, axis=1, kind="stable")
    rank = 1 + (order == y[:, None]).argmax(1)
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    p = np.exp(logp)
    return dict(rank=rank, confidence=p.max(1), nll=-logp[np.arange(len(y)), y],
                brier=((p - np.eye(4)[y]) ** 2).sum(1))


def load(run, tag, root=ROOT, index=INDEX):
    safe = r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"
    require(re.fullmatch(safe, run) and re.fullmatch(safe, tag), "Invalid run ID or tag")
    folder = root / run
    s = json.loads((folder / "reports" / tag / "summary.json").read_text("utf8"))
    arms, seeds = s["arms"], s["seeds"]
    require((s["run_id"], s["split"]) == (run, "dev"), "Wrong report")
    require(arms and len(set(arms)) == len(arms) and all(re.fullmatch(safe, a) for a in arms)
            and set(arms) == set(s["resources"]) == set(s["metrics"]), "Invalid arms")
    require(seeds and len(set(seeds)) == len(seeds) and all(type(i) is int and i >= 0 for i in seeds),
            "Invalid seeds")
    digest = s["validation"]["manifest"]["eval_index_sha256"]
    rows = csv.DictReader(io.StringIO(verified(index, digest).decode("utf8")))
    dev = [(r["id"], "ABCD".index(r["gold"])) for r in rows if r["split"] == "dev"]
    ids, gold = map(np.asarray, zip(*dev))
    require(len(ids) == len(set(ids)) == s["n"] > 0, "Wrong dev index")
    results, epochs = {}, {}
    for arm in arms:
        budgets = sorted(map(int, s["metrics"][arm]))
        require(budgets in ([1], [1, 2, 3, 4]), "Invalid budget axis")
        for i, (seed, record) in enumerate(zip(seeds, s["resources"][arm], strict=True)):
            path = folder / arm / f"s{seed}"
            hashes = record["sha256"]
            ev = json.loads(verified(path / "eval_dev.json", hashes["eval_dev.json"]))
            for item in (record, ev):
                require((item["run_id"], item["seed"], item["arm"]) == (run, seed, arm), f"Wrong cell {path}")
            require(ev["split"] == "dev" and ev["eval_index_sha256"] == digest
                    and ev["budgets"] == budgets == ev["validation"]["budget_order"], f"Wrong split or K {path}")
            with np.load(io.BytesIO(verified(path / "dev.npz", hashes["dev.npz"])), allow_pickle=False) as a:
                z, y = a["logits"], a["gold"]
                require(np.array_equal(ids, a["ids"]) and y.dtype.kind in "iu"
                        and np.array_equal(gold, y), f"IDs or gold mismatch: {path}")
            require(z.shape == (len(ids), len(budgets), 4) and z.dtype == np.float32
                    and np.isfinite(z).all(), f"Invalid logits: {path}")
            for j, k in enumerate(budgets):
                row = results[arm, seed, k] = scores(z[:, j], gold)
                require((row["rank"] == 1).sum() == s["metrics"][arm][str(k)]["correct_each"][i],
                        f"Correct count mismatch: {path} K{k}")
            if arm in ("B0", "R3A") and {"B0", "R3A"} <= set(arms):
                t = json.loads(verified(path / "train.json", hashes["train.json"]))
                require((t["run_id"], t["seed"], t["arm"]) == (run, seed, arm)
                        and t["chosen"] == record["chosen"], f"Wrong training metadata: {path}")
                epochs[arm, seed] = t
        for k in budgets:
            for metric in ("nll", "brier"):
                mean = np.mean([results[arm, seed, k][metric] for seed in seeds])
                require(np.isclose(mean, s["metrics"][arm][str(k)][metric], atol=1e-10, rtol=1e-10),
                        f"Report {metric} mismatch: {arm} K{k}")
    return s, results, epochs


def confidence_row(row):
    hit = row["rank"] == 1
    conf, nll = row["confidence"], row["nll"]
    extreme = (~hit) & (conf > .99)
    def avg(values):
        return f"{values.mean():.5f}" if len(values) else "—"
    share = f"{100 * nll[extreme].sum() / nll.sum():.2f}%" if nll.sum() else "—"
    return [hit.sum(), avg(conf), avg(conf[~hit]), avg(nll[hit]), avg(nll[~hit]), extreme.sum(), share]


def transitions(before, after, baseline):
    a, b = before["rank"] == 1, after["rank"] == 1
    masks = (a & b, ~a & b, a & ~b, ~a & ~b)
    delta = np.column_stack([after[key] - before[key] for key in ("nll", "brier")])
    parts = np.array([delta[m].sum(0) / len(a) for m in masks])
    require(sum(m.sum() for m in masks) == len(a) and np.allclose(parts.sum(0), delta.mean(0),
            atol=1e-12, rtol=1e-12), "Contribution totals disagree")
    rows = []
    for i, (name, mask, (nll, brier)) in enumerate(zip(("同对", "改对", "改错", "同错"), masks, parts)):
        second = mask & ((before if i == 1 else after)["rank"] == 2)
        rows.append([name, mask.sum(), second.sum() if i in (1, 2) else "—",
                     baseline[mask].sum() if baseline is not None else "—",
                     baseline[second].sum() if baseline is not None and i in (1, 2) else "—",
                     f"{nll:+.6f}", f"{brier:+.6f}"])
    return rows + [["合计", len(a), "—", "—", "—", *(f"{d:+.6f}" for d in delta.mean(0))]]


def render(s, results, epochs, tag):
    lines = [f"# 判别实验错误分析 · {s['run_id']} / {tag}", "",
             f"开发集 {s['n']} 题。置信度取四项 softmax 的最大值。极高置信错误要求置信度严格大于 99%，"
             "其 NLL 份额以全部题目的 NLL 总和为分母。并列按 ABCD 顺序。", ""]
    def table(title, header, rows):
        lines.extend([f"## {title}", "", "| " + " | ".join(header.split()) + " |",
                      "|" + "---|" * len(header.split())])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")
    table("置信度与错误", "组 种子 K 答对 平均置信度 错题平均置信度 对题NLL 错题NLL 极高置信错误 其NLL份额",
          [[*key, *confidence_row(r)] for key, r in results.items()])
    parts, fixed = [], []
    for seed in s["seeds"]:
        base = results.get(("B0", seed, 1))
        hit = base["rank"] == 1 if base is not None else None
        for arm in s["arms"]:
            if (arm, seed, 3) in results:
                a, b, title = results[arm, seed, 1], results[arm, seed, 3], f"{arm} K1→K3"
            elif arm == "R3A" and base is not None:
                a, b, title = base, results[arm, seed, 1], "B0→R3A"
            else:
                continue
            parts.extend([[title, seed, *r] for r in transitions(a, b, hit)])
        if ("R3A", seed) in epochs:
            left, right = epochs["B0", seed], epochs["R3A", seed]
            for i, (x, y) in enumerate(zip(left["history"], right["history"], strict=True), 1):
                a, b = x["dev"], y["dev"]
                require(x["epoch"] == y["epoch"] == i and a["n"] == b["n"] == s["n"], "Epoch mismatch")
                fixed.append([seed, i, a["correct"], b["correct"], b["correct"] - a["correct"],
                              f'{b["nll"]-a["nll"]:+.6f}', f'{b["brier"]-a["brier"]:+.6f}',
                              f'{left["chosen"]}/{right["chosen"]}'])
    if parts:
        lines.extend(["差值按箭头终点减起点。每类贡献为该类逐题损失差之和除以全部题数，合计用未舍入值校验。"
                      "第二名指改对前或改错后正确项的排名。B0 命中分别统计整个类别与其中的第二名子集。"
                      "同错包含换成另一错误答案的题。", ""])
        table("答案转移与损失贡献", "比较 种子 类别 题数 第二名 B0命中 B0命中第二名子集 ΔNLL ΔBrier", parts)
    if fixed:
        table("训练期相同轮次的开发集差值（R3A − B0）",
              "种子 轮次 B0答对 R3A答对 净增 ΔNLL ΔBrier 选中轮B0/R3A", fixed)
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    print(render(*load(args.run_id, args.tag), args.tag))
