"""CPU-only cross-run S5 comparison. Read verified dev and rotation files, print Markdown."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_report as dr
import permutation_report as pr
from rank_audit import ROOT, read, report, require, sha

from attention import tree_distill as student

CONTROLS = ("R2C", "B0")


def inputs():
    index = report.index_rows("dev")
    excluded = pr.perm.exclusions(pr.perm.dev_rows())
    keep = np.array([r["example_id"] not in excluded for r in index])
    require(len(index) == 1562 and keep.sum() == 1488, "Different dev population or exclusions")
    files = read(report.HERE.parent / "repo.json")["Data"]["Files"]
    facts = dict(model={f["Path"]: f["Sha256"] for f in files}, manifest=dr.manifest(sha(report.INDEX)))
    return index, excluded, keep, facts


def load_student(folder, run, seed, index, checks):
    """Compare every model/recipe field to the already audited R2C control."""
    link = checks["link"]
    control = read(ROOT / link["source_run"] / "R2C" / f"s{seed}/config.json")
    expected = {**control, "arm": "S5", "run_id": run, "distillation": link,
                "source_sha256": {**control["source_sha256"], **student.extra_sources()}}
    expected["hyperparameters"]["loss"] += "+0.2*teacher_CE"
    del expected["environment"]
    c, t, ev = (read(folder/f) for f in ("config.json","train.json","eval_dev.json"))
    dr.expect(c, **expected)
    protocol = checks["protocol"]
    for obj in (c, ev):
        require(report._environment(obj["environment"]) == protocol["environment"], "Unmatched environment")
    hashes = {f: sha(folder/f) for f in ("config.json","train.json","dev.npz","eval_dev.json","best.pt")}
    common = {k: c[k] for k in ("arm","run_id","seed","head","params","new_params","deterministic","distillation")}
    require(t["device"] in ("cuda", "cuda:0"), "Expected CUDA training")
    identity = dict(**common, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"],
                    device=t["device"])
    dr.expect(t, **identity, short=False, smoke=False, updates=801, gate_path="P0", selection_k=1,
              base_params=dr.BASE, train_tokens=c["data"]["train_tokens"], micro_scale=protocol["micro_scale"])
    for key in ("new_param_grads", "new_param_delta"):
        require(set(t[key]) == set(c["new_param_names"]) and all(0 < v < math.inf for v in t[key].values()), key)
    dr.expect(ev, **identity, split="dev", n=len(index), budgets=[1], tree="R2C",
              train_sha256=hashes["train.json"], dev_sha256=hashes["dev.npz"],
              eval_index_sha256=sha(report.INDEX), precision=c["precision"], model_sha256=c["model_sha256"],
              source_sha256=c["source_sha256"], validation=dict(ids_match=True, gold_match=True, finite=True,
                                                               budget_order=[1]))
    timing = ev["latency"]["1"]
    require(set(ev["latency"]) == {"1"} and timing["batch_count"] == 36 and timing["seconds"] > 0
            and ev["peak_gib"] == timing["peak_gib"] > 0
            and abs(timing["seconds"]*1000/len(index) - timing["ms_per_sample"]) < .0001, "Invalid timing")
    with np.load(folder/"dev.npz", allow_pickle=False) as d:
        ids, gold, z = d["ids"], d["gold"], d["logits"]
    require(z.dtype == np.float32 and gold.dtype.kind in "iu", "Unexpected score format")
    report.validate_score_arrays(ids, gold, z, index, [1])
    score = dr.rank_scores(z[:, 0], gold)
    costs = dr.history(t, score, student.SPEC, seed)
    require(costs == checks["cost", True, seed, True, False], "Layer-token cost differs from R2C")
    return {1: score}, dict(**common, sha256=hashes, chosen=t["chosen"], train_tokens=t["train_tokens"],
             layer_tokens=t["layer_tokens"], train_seconds=t["total_seconds"], train_peak_gib=t["peak_gib"],
             eval_peak_gib=ev["peak_gib"], latency=ev["latency"], hyperparameters=c["hyperparameters"],
             source_sha256=c["source_sha256"], eval_gpu=ev["environment"]["visible_devices_env"])


def load_cell(run, perm_run, arm, seed, data, checks):
    index, excluded, keep, facts = data
    folder = ROOT / run / arm / f"s{seed}"
    if arm == "S5":
        scores, cost = load_student(folder, run, seed, index, checks)
        meta = read(ROOT / perm_run / arm / f"s{seed}/summary.json")
        dr.expect(meta, script_sha256=student.extra_sources(), cache_run=checks["link"]["cache_run"])
    else:
        scores, cost = dr.load(folder, arm, seed, run, index, facts, checks)
    require(set(scores) == {1} and cost["deterministic"] is True, f"Expected deterministic K1: {arm}")
    require(cost["eval_gpu"] == checks.setdefault("timing_gpu", cost["eval_gpu"]), "Timing GPU mismatch")
    rotated = pr.load(run, perm_run, arm, seed, index, excluded, keep)
    require(np.array_equal(rotated["pred"][:, 0], scores[1]["pred"][keep]), "ABCD content mismatch")
    cost["permutation_sha256"] = sha(ROOT / perm_run / arm / f"s{seed}/summary.json")
    scores[1]["gold"] = np.array([r["answer"] for r in index])
    return scores[1], cost, rotated


def compare(candidate, control, groups, keep):
    a, _, x = candidate
    b, _, y = control
    paired = report.paired_compare((a["rank"] == 1)[None], (b["rank"] == 1)[None],
                                   groups, a["pred"][None], b["pred"][None])
    paired["changed"] = int((a["pred"] != b["pred"]).sum())
    for loss in ("nll", "brier"):
        paired[loss] = float((a[loss] - b[loss]).mean())
    filtered = np.unique(groups[keep], return_inverse=True)[1]
    correct_a = x["pred"] == a["gold"][keep, None]
    correct_b = y["pred"] == b["gold"][keep, None]
    paired["mean"] = pr.paired(correct_a.T, correct_b.T, filtered)
    paired["all"] = pr.paired(x["all_correct"][None], y["all_correct"][None], filtered)
    # Pool the six differences per question, then bootstrap whole stem groups.
    paired["flip"] = pr.paired(x["flip_pairs"], y["flip_pairs"], filtered)
    return paired


def render(cells, groups, keep, seed, source, run, source_perm, perm_run, cache):
    cache_tokens = sum(x["layer_tokens"] for x in cache["costs"].values())
    lines = [f"# S5 中性树形点积蒸馏 · seed {seed}", "",
             f"S5 来自 `{run}`，对照来自 `{source}`，四序回放分别为 `{perm_run}` 和 `{source_perm}`。"
             "主比较 S5 − R2C 固定模型与训练设置，加入 0.2 倍软标签交叉熵。B0 是单遍字母基线，"
             "同时也是冻结的教师。正式评测只按原序做单次前向。", "",
             f"训练缓存 `{cache['run_id']}` 逐题按内容平均四序 softmax，温度为 1。"
             f"{cache['kept']} 题加入软标签，{cache['n']-cache['kept']} 道风险题只用真实标签。"
             f"教师离线推理共 {cache_tokens} 层 token，含分词耗时 {cache['seconds_including_tokenization']:.2f} 秒，"
             f"显存峰值 {cache['peak_gib']:.3f} GiB。该开销在学生训练之外单列。", "",
             f"缓存 SHA-256 `{cache['cache_sha256']}`", ""]
    def table(title, heading, rows):
        lines.extend(["## " + title, "", "|" + heading.replace(" ", "|") + "|", "|" + "---|" * len(heading.split())])
        lines.extend("|" + "|".join(map(str, r)) + "|" for r in rows)
        lines.append("")

    formal, resources, rotations = [], [], []
    for arm, (a, cost, rot) in cells.items():
        hit = a["rank"] == 1
        formal.append([arm, cost["chosen"], hit.sum(), f"{hit.mean()*100:.4f}",
                       f"{a['nll'].mean():.6f}", f"{a['brier'].mean():.6f}"])
        resources.append([arm, cost["params"], cost["new_params"], cost["layer_tokens"], cost["train_seconds"],
                          cost["train_peak_gib"], cost["eval_peak_gib"], cost["latency"]["1"]["ms_per_sample"]])
        m = rot["metrics"]
        rates = [m["per_order"][name]["accuracy_pct"] for name in pr.perm.NAMES]
        rates.extend(m[k] for k in ("mean_accuracy_pct", "worst_order_accuracy_pct", "all_correct_pct",
                                    "pairwise_flip_pct", "any_flip_pct"))
        rotations.append([arm, *(f"{v:.3f}" for v in rates), m["tied_max_count"]])
    pairs = {b: compare(cells["S5"], cells[b], groups, keep) for b in CONTROLS}
    table(f"正式原序 · dev {len(groups)} 题", "组 选中轮 答对 准确率% NLL Brier", formal)
    table("原序配对 · S5 减对照", "对照 Δpp 95%区间 改对 改错 换答 换答率% ΔNLL ΔBrier",
          [[b, f"{p['pp']:+.4f}", p["ci95"], p["fixed"][0], p["spoiled"][0], p["changed"],
            p["answer_change_rate"], f"{p['nll']:+.6f}", f"{p['brier']:+.6f}"] for b, p in pairs.items()])
    table("训练与单遍推理成本", "组 参数 新增参数 含填充层token 训练秒 训练峰值GiB 评测峰值GiB 毫秒/题", resources)
    table(f"位置稳健性 · 排除 {int((~keep).sum())} 道风险题，保留 {int(keep.sum())} 题",
          "组 ABCD% BCDA% CDAB% DABC% 均值% 最差% 四序全对% 六对翻转% 任一翻转% 最高分并列题次", rotations)
    table("四序配对 · S5 减对照（百分点）", "对照 四序均值差 95%区间 四序全对差 95%区间 六对翻转差 95%区间",
          [[b, f"{p['mean']['pp']:+.4f}", p["mean"]["ci95"], f"{p['all']['pp']:+.4f}", p["all"]["ci95"], f"{p['flip']['pp']:+.4f}", p["flip"]["ci95"]]
           for b, p in pairs.items()])
    lines.append("各序按显示位置选最高分，并列取靠前项，再映回原内容。四序全对要求同一题四次都正确。"
                 "六对翻转率按题平均六种排列对的答案内容差异，越低越稳定。未做投票。"
                 "各项区间按题干组配对重采样 10,000 次，种子 62194。单种子开发集结果仅作筛选，"
                 "区间不涵盖训练随机性，也未校正多重比较。")
    metrics = {arm: dict(correct=int((a["rank"]==1).sum()), pct=float((a["rank"]==1).mean()*100),
                         nll=float(a["nll"].mean()), brier=float(a["brier"].mean()), rotations=r["metrics"])
               for arm, (a, cost, r) in cells.items()}
    summary = dict(run_id=run, seed=seed, source_run=source, source_perm=source_perm, perm_run=perm_run,
                   split="dev", n=len(groups), eligible=int(keep.sum()), cache=cache, metrics=metrics,
                   paired=pairs, costs={a: cell[1] for a, cell in cells.items()})
    return "\n".join(lines), summary


def build(run_id, source_run, perm_run, source_perm, seed, cache_run="s5cache01"):
    runs = (run_id, source_run, perm_run, source_perm, cache_run)
    require(len(set(runs)) == len(runs) and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", n) for n in runs)
            and 0 <= seed < 2**32, "Invalid run or seed")
    data = inputs()
    checks = {}
    cells = {}
    for arm in CONTROLS:
        cells[arm] = load_cell(source_run, source_perm, arm, seed, data, checks)
    train_rows = student.dt.tr.load_chinese_splits()[0]
    _, link, cache = student.load_cache(cache_run, source_run, seed, train_rows)
    checks["link"] = link
    teacher = cells["B0"][1]
    for name in pr.perm.NAMES:
        timing = cache["costs"][name]
        require(timing["batch_count"] == 267 and timing["seconds"] > 0 and timing["peak_gib"] > 0
                and timing["layer_tokens"] >= 28*timing["train_tokens"] > 0, "Invalid cache costs")
    require(cache["costs"]["ABCD"]["layer_tokens"]*3 == teacher["layer_tokens"] and
            cache["costs"]["ABCD"]["train_tokens"] == teacher["train_tokens"], "Teacher cost mismatch")
    cells = {"S5": load_cell(run_id, perm_run, "S5", seed, data, checks), **cells}
    groups = np.array([r["stem_group"] for r in data[0]])
    return render(cells, groups, data[2], seed, source_run, run_id, source_perm, perm_run, cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="s501")
    parser.add_argument("--source-run", default="decision01")
    parser.add_argument("--perm-run", default="perms501")
    parser.add_argument("--source-perm", default="permdecision01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-run", default="s5cache01")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    args = vars(parser.parse_args())
    as_json = args.pop("json")
    md, result = build(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) if as_json else md)
