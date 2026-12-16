"""CPU audit of B0 and T1C. Only the original development split is read for scoring."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_audit as base
import baseline_features as features
import decision_report as dr
import rank_audit as ranks
import short_joint_report as joint
import verify_decision as verify
from verify_decision import ROOT, HERE, REPO, INDEX, check, digest, match, read

LOCK_SHA = "074ea9b0808e149ec24c0550cc5480aff2c529b67638f44c0a9d291907775070"
MANIFEST_SHA = "a017cdc2ea33f45165675b16ed9820834234c6d156ae7ea02600ab4c9a1eaf46"
OLD = (42, 43, 44)
NEW = (45, 46)
SOURCES = {"B0": "decision01", "T1C": "t101"}
POINTS = ("B0", "K1", "K2", "K3")
PAIRS = (("K3", "B0"), ("K1", "B0"), ("K3", "K1"), ("K2", "B0"), ("K2", "K1"), ("K3", "K2"))


def locked(root):
    folder = root/"ulock02"
    check(digest(folder/"lock.json") == LOCK_SHA and digest(folder/"manifest.sha256") == MANIFEST_SHA,
          "Invalid lock digest")
    for line in (folder/"manifest.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        check(digest(folder/name) == expected, f"Snapshot mismatch {name}")
    lock = read(folder/"lock.json")
    check(digest(HERE/"gradient_capture.py") ==
          digest(folder/"source/QwenLogic/LoopLab/attention/gradient_capture.py"), "Capture version changed")
    check(lock["data"] == "dev", "Invalid split")
    match(lock, seeds=list(OLD+NEW), new=list(NEW))
    return lock


def capture(path, run, seed, ref):
    folder = path/"probes"
    meta = read(folder/"summary.json")
    match(meta, run_id=run, seed=seed, arm="T1C", steps=[0, 400, 801], dtype="bfloat16",
          config_sha256=ref["sha256"]["config.json"], train_sha256=ref["sha256"]["train.json"],
          script_sha256=digest(HERE/"gradient_capture.py"))
    match(meta["card"], physical_index=ref["train_card"], uuid=ref["train_gpu"])
    for step, row in zip(meta["steps"], meta["checkpoints"], strict=True):
        match(row, step=step, file=f"step{step:03d}.pt")
        match(read(folder/f"step{step:03d}.json"), **row, config_sha256=meta["config_sha256"],
              script_sha256=meta["script_sha256"])
        check(row["seconds"] > 0 and (folder/row["file"]).stat().st_size == row["bytes"] and
              digest(folder/row["file"]) == row["sha256"], "Probe checkpoint mismatch")
    match(meta, capture_seconds=sum(item["seconds"] for item in meta["checkpoints"]))
    return meta


def template(c):
    # UUID, timestamp and git working-tree status vary. Executed source
    # digests, model, data, precision and the software stack must match.
    return dict({k: v for k, v in c.items() if k not in ("run_id", "seed", "environment")},
                environment=ranks.report._environment(c["environment"]))


def load(run_id, seeds, root=ROOT):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) and run_id not in SOURCES.values(), "Invalid run")
    lock = locked(root)
    match(lock, batch=run_id)
    rows = ranks.report.index_rows("dev")
    check(len(rows) == len(set(r["example_id"] for r in rows)) == 1562, "Bad dev index")
    template_cfg = {a: read(root/run/a/"s42/config.json") for a, run in SOURCES.items()}
    match(lock, arms={arm: {k:v for k,v in cfg.items() if k not in ("environment","seed","run_id")}
                      for arm, cfg in template_cfg.items()})
    ref = template_cfg["B0"]
    shared = dict(validation=dict(model=ref["model_sha256"], manifest=ref["data"]["manifest"]))
    verify.validate_inputs(shared)
    match(ref["precision"], deterministic=True, matmul_tf32=False, cublas_workspace_config=":4096:8")
    match(ref["hyperparameters"], micro_scale=1.)
    copied = dr.sources(None)
    path = HERE/"transfer_train.py"
    copied[str(path.relative_to(REPO))] = digest(path)
    control = dict(source_sha256=copied, hyperparameters=joint.tr.recipe("S4J", 1.))
    data, resources = {name: [] for name in POINTS}, {a: [] for a in SOURCES}
    for seed in seeds:
        for arm, old in SOURCES.items():
            run = old if seed in OLD else run_id
            path = root/run/arm/f"s{seed}"
            c = read(path/"config.json")
            match(c, arm=arm, run_id=run, seed=seed)
            check(template(c) == template(template_cfg[arm]), f"Configuration drift: {path}")
            if seed in NEW:
                match(c["environment"]["git"], sha=lock["git"])
            if arm == "B0":
                values, rec = dr.load(path, arm, seed, run, rows, shared["validation"], shared)
                check(rec["eval_gpu"] == verify.GPU2 if seed in OLD else rec["eval_gpu"] in (joint.GPU3, joint.GPU4),
                      "Unexpected B0 eval device")
                train_gpu = joint.card(c["environment"])
                check(seed in OLD or train_gpu in (joint.GPU3, joint.GPU4), "Unexpected B0 training device")
                rec.update(train_gpu=train_gpu, train_card=joint.CARDS[train_gpu], eval_card=joint.CARDS[rec["eval_gpu"]])
                t = read(path/"train.json")
                check(all(r["layer_tokens"] == 2499425*28 for r in t["history"]), "B0 training cost")
                verify.check_history(t, verify.strategy("B0"), seed,
                                     dict(rank=values[1]["rank"], nll=values[1]["nll"].mean(),
                                          brier=values[1]["brier"].mean()), len(rows))
                rec["history"] = t["history"]
                data["B0"].append(values[1])
            else:
                values, rec = joint.load_short(root/run, arm, seed, rows, shared, control)
                for k in (1, 2, 3):
                    data[f"K{k}"].append(values[k])
            rec["training_git"] = c["environment"]["git"]
            if seed in OLD:
                for name, value in rec["sha256"].items():
                    check(lock["checksums"][str((path/name).relative_to(REPO))] == value, "Historical hash mismatch")
            if arm == "T1C" and seed == 46:
                rec["capture"] = capture(path, run, seed, rec)
            resources[arm].append(rec)
    return rows, {key: ranks.stack(items) for key, items in data.items()}, resources, shared


def cohorts(seeds):
    for j, seed in enumerate(seeds):
        yield str(seed), [j]
    yield "42–44", [seeds.index(seed) for seed in OLD]
    if all(seed in seeds for seed in NEW):
        yield "45–46", [seeds.index(seed) for seed in NEW]
        yield "42–46", list(range(len(seeds)))


def by_seed(seeds, scores, groups, resources):
    result = {}
    for label, idx in cohorts(seeds):
        values = {key: {k: v[idx] for k, v in x.items()} for key, x in scores.items()}
        metrics = {key: dict(ranks.metrics(x), correct=int((x["rank"] == 1).sum()),
                             correct_each=(x["rank"] == 1).sum(1).tolist()) for key, x in values.items()}
        pairs = {f"{a}-{b}": base.paired(values[b], values[a], groups) for a, b in PAIRS}
        b, l, d = [values[k]["rank"] == 1 for k in ("B0", "K1", "K3")]
        code = base.combination(b, l, d)
        epoch = {}
        for arm, records in resources.items():
            rows = [records[j]["history"][2]["dev"] for j in idx]
            epoch[arm] = dict(correct=sum(r["correct"] for r in rows),
                              nll=float(np.mean([r["nll"] for r in rows])), brier=float(np.mean([r["brier"] for r in rows])))
        result[label] = dict(seeds=[seeds[j] for j in idx], metrics=metrics, paired=pairs, epoch3=epoch,
                             decomposition=base.decompose(code), oracle=base.upper_bounds(b, l, d))
    return result


def events(scores):
    b, l, d = [scores[key]["rank"] == 1 for key in ("B0", "K1", "K3")]
    codes = base.combination(b, l, d)
    masks = {f"{i:03b}": codes == i for i in range(8)}
    masks.update(B0_to_K3_fix=~b & d, B0_to_K3_break=b & ~d, K1_to_K3_fix=~l & d, K1_to_K3_break=l & ~d,
                 B0_to_K1_fix=~b & l, B0_to_K1_break=b & ~l)
    return codes, masks


def consensus(seeds, masks):
    result = {}
    for label, idx in cohorts(seeds):
        if len(idx) == 1:
            continue
        result[label] = {}
        for name, mask in masks.items():
            n = mask[idx].sum(0)
            result[label][name] = dict(total=int(n.sum()), union=int((n > 0).sum()), all=int((n == len(idx)).sum()),
                                       frequencies=np.bincount(n, minlength=len(idx)+1).tolist(),
                                       at_least={str(i): int((n >= i).sum()) for i in range(1, len(idx)+1)})
    return result


def per_item(rows, seeds, scores, text, codes):
    for i, r in enumerate(rows):
        for j, seed in enumerate(seeds):
            row = dict(id=r["example_id"], stem_group=r["stem_group"], seed=seed, gold="ABCD"[r["answer"]],
                       BLD=f"{codes[j, i]:03b}", **{key: v[i] for key, v in text.items()})
            for name, x in scores.items():
                row[name+"_pred"] = "ABCD"[x["pred"][j, i]]
                row.update({name+"_"+k: x[k][j, i] for k in ("rank", "gold_p", "confidence", "margin", "nll", "brier")})
            yield row


def memberships(rows, seeds, text, masks):
    for label, values in masks.items():
        for i in np.flatnonzero(values.any(0)):
            r = rows[i]
            yield dict(event=label, id=r["example_id"], stem_group=r["stem_group"],
                       seeds=",".join(str(s) for s, hit in zip(seeds, values[:, i]) if hit),
                       count=int(values[:, i].sum()), **{key: v[i] for key, v in text.items()})


def profiles(scores, text, masks):
    """Describe each repeated item once, averaging its event-matching seeds."""
    result = {}
    for name, mask in masks.items():
        counts = mask.sum(0)
        selected = counts >= 2
        if not selected.any():
            continue
        def item_mean(x):
            return float(((x*mask).sum(0)[selected]/counts[selected]).mean())
        result[name] = dict(n=int(selected.sum()), tokens=float(text["tokens"][selected].mean()),
                            conditions=float(text["conditions"][selected].mean()),
                            question=dict(Counter(text["question"][selected].tolist())),
                            **{k: {m: item_mean(scores[k][m]) for m in ("margin", "confidence", "gold_p")}
                               for k in ("B0", "K1", "K3")})
    return result


def csv_file(path, items):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for item in items:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(item))
                writer.writeheader()
            writer.writerow(item)


def render(s):
    parts = s["cohorts"]
    lines = ["# U0-A / U2-C · 短循环开发集复核", "",
             f"开发集 {s['n']} 题，{s['stems']} 个题干组。B0 为独立单遍。K1、K2、K3 均从输入独立执行，"
             "使用同一份按 K3 正确数、较低 NLL、较早轮次选出的 T1C 权重。B0 按 K1 选轮。"
             "主比较为 K3 减 B0，K1 与 K2 为诊断。", ""]
    if "45–46" in parts:
        p = parts["45–46"]["paired"]["K3-B0"]
        net = [parts[str(j)]["paired"]["K3-B0"]["net"] for j in NEW]
        lines.append(f"新增种子 45、46 分别净增 {net[0]:+d}、{net[1]:+d} 题，"
                     f"平均准确率差 {p['delta_pp']:+.4f} 个百分点，95% 区间 {p['ci95']}。")
    else:
        lines.append("仅核验历史种子 42–44。未包含新增种子，不能作为新增复验结果。")
    lines.extend(["", "合并行按种子题次计数。同一题先平均种子配对差，再按题干组有放回抽样 10,000 次（62194）"
                  "计算准确率差的 95% 百分位区间。区间仅反映题干抽样，未校正多重比较。"
                  "各组共享开发集且使用开发集选轮，重复种子不能消除选择偏差。", ""])

    def table(title, header, rows):
        lines.extend(["## "+title, "", "| "+" | ".join(header.split())+" |", "|"+"---|"*len(header.split())])
        lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
        lines.append("")

    def pairs(primary):
        for label, section in parts.items():
            for key, m in section["paired"].items():
                if (key == "K3-B0") == primary:
                    yield [label, key, m["fixed"], m["spoiled"], m["net"], f"{m['delta_pp']:+.4f}", m["ci95"],
                           m["changed"], f"{m['same_pct']:.3f}", m["rank_better"], m["rank_worse"],
                           f"{m['delta_nll']:+.6f}", f"{m['delta_brier']:+.6f}"]

    header = "种子 比较 改对 改错 净增 差pp 95%区间 换答 同答率% 排名上升 下降 ΔNLL ΔBrier"
    table("主比较", header, pairs(True))
    table("各预算表现", "种子 端点 正确数 准确率% 平均正解排名 Top2% 正解概率% 最大概率% NLL Brier ECE百分点",
          ([label, key, m["correct"], f"{m['top1']*100:.4f}", f"{m['mean_rank']:.4f}",
            *(f"{m[k]*100:.4f}" for k in ("top2", "gold_p", "confidence")),
            f"{m['nll']:.6f}", f"{m['brier']:.6f}", f"{m['ece10']*100:.4f}"]
           for label, section in parts.items() for key, m in section["metrics"].items()))
    lines.extend(["正解排名从 1 开始，同分按 A 到 D。ECE 按最大选项概率分十个等宽箱，合并行按全部题次计算。"
                  "改对改错从右侧到左侧计，换答包括两次都错的换答。", ""])
    table("浅层起点、追加计算和 K2 诊断", header, pairs(False))
    table("固定第 3 轮敏感性分析", "种子 B0正确 K3正确 净增 B0_NLL K3_NLL B0_Brier K3_Brier",
          ([label, b["correct"], d["correct"], d["correct"]-b["correct"], f"{b['nll']:.6f}", f"{d['nll']:.6f}",
            f"{b['brier']:.6f}", f"{d['brier']:.6f}"] for label, section in parts.items()
           for b, d in [(section["epoch3"]["B0"], section["epoch3"]["T1C"])]))
    lines.extend(["各轮只存训练期汇总，固定第 3 轮无法还原未选中权重的逐题区间。", ""])
    table("三位码 · B0、K1、K3", "种子 "+" ".join(base.BITS)+" 净恢复 净新增 总新增 总丢失",
          ([label, *m["counts"].values(), m["net_recovery"], m["net_new"], m["added"], m["lost"]]
           for label, section in parts.items() for m in [section["decomposition"]]))
    lines.extend(["1 表示正确。101 为恢复，001 为深层新增，011 为浅层新增且保持，110 为破坏共同正确。"
                  "净恢复 101−110 与净新增 001−010 之和等于 K3−K1。总新增 001+011 减总丢失 100+110 等于 K3−B0。", ""])
    table("相同题号的跨种子重合", "种子 事件 题次 不同题号 ≥2 ≥3 ≥4 ≥5 全部种子",
          ([label, name, m["total"], m["union"], *[m["at_least"].get(str(i), "—") for i in range(2, 6)], m["all"]]
           for label, entries in s["consensus"].items() for name, m in entries.items()))
    lines.extend(["fix、break 分别表示由错到对、由对到错。重复事件按同一题号对齐。"
                  "事件对应的题号和种子见 memberships.csv，逐题排名、置信度、候选分差见 predictions.csv。"
                  "候选差距为最高与次高 logit 之差。条件词按题干正则计数，提问类别按关键词首匹配并保留其他。"
                  "文本代理、答案变化和置信度都不能证明内部逻辑链。", ""])

    table("至少两种子出现的题目", "事件 题数 平均token 平均条件词 提问类别及题数 B0分差 K1分差 K3分差",
          ([key, m["n"], f"{m['tokens']:.1f}", f"{m['conditions']:.2f}",
            "、".join(f"{k}{n}" for k,n in m["question"].items()),
            *(f"{m[k]['margin']:.3f}" for k in ("B0", "K1", "K3"))] for key, m in s["profiles"].items()))
    lines.extend(["每个事件按不同题号等权，候选差距只平均事件发生的种子。各事件可重叠。", ""])

    def costs():
        for arm, records in s["resources"].items():
            for r in records:
                for k, t in r["latency"].items():
                    yield [arm, r["seed"], r["chosen"], r["train_card"], r["params"], r["layer_tokens"],
                           r["train_seconds"], r["train_peak_gib"], r["eval_card"], k, t["ms_per_sample"],
                           f"{1000*t['seconds']/t['batch_count']:.4f}", t["peak_gib"]]
    table("实际资源", "组 种子 选轮 训练卡 参数 层token 更新秒 训练峰值GiB 评测卡 K 毫秒/题 毫秒/批 评测峰值GiB", costs())
    lines.extend(["训练成本按预算重复列示，层 token 含填充，显存为框架分配峰值。"
                  "只在相同硬件与计时条件下比较延迟。B0 仅执行 K1，微批上限按预算分区抽样，"
                  "T1C 每微批 2,350 token，独立执行 K1、K3 各半。训练开销不同，不能从结果差单独归因于循环机制。", ""])
    for rec in s["resources"]["T1C"]:
        if "capture" in rec:
            seconds = rec["capture"]["capture_seconds"]
            lines.append(f"T1C 种子 46 的三次只读快照耗时 {seconds:.3f} 秒，已包含在更新计时内。")
    return "\n".join(lines)


def build(run_id, output_dir, old_only=False, root=ROOT):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    seeds = OLD if old_only else OLD+NEW
    rows, scores, resources, shared = load(run_id, seeds, root)
    text = features.text_features(features.aligned_rows(rows))
    groups = np.array([r["stem_group"] for r in rows])
    codes, masks = events(scores)
    s = dict(run_id=run_id, split="dev", seeds=list(seeds), old_only=old_only, n=len(rows), stems=len(set(groups)),
             lock_sha256=LOCK_SHA, manifest_sha256=MANIFEST_SHA, primary="K3-B0", primary_seeds=[] if old_only else list(NEW), resources=resources,
             cohorts=by_seed(seeds, scores, groups, resources), consensus=consensus(seeds, masks),
             profiles=profiles(scores, text, masks), text_rules=dict(conditions=features.CONDITIONS, types=features.TYPES),
             protocol=shared["protocol"], validation=shared["validation"], index_sha256=digest(INDEX),
             code_sha256={name: digest(HERE/name) for name in ("validation_report.py", "decision_report.py",
                          "short_joint_report.py", "transfer_report.py", "verify_decision.py", "baseline_audit.py",
                          "baseline_features.py", "rank_audit.py", "short_loop_validation_plan.md")})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp)/"report"
        draft.mkdir()
        csv_file(draft/"predictions.csv", per_item(rows, seeds, scores, text, codes))
        csv_file(draft/"memberships.csv", memberships(rows, seeds, text, masks))
        with (draft/"report.md").open("x", encoding="utf8") as f:
            f.write(render(s))
        s["output_sha256"] = {path.name: digest(path) for path in draft.iterdir()}
        ranks.write(draft/"summary.json", s)
        if out.exists():
            raise FileExistsError(out)
        draft.rename(out)
    return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="u001")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--old-only", action="store_true")
    args = parser.parse_args()
    result = build(**vars(args))
    print(args.output_dir/"report.md", result["seeds"])
