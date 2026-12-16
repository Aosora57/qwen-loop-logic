"""U1B matched-compute replication on the historical development set, seeds 42–44."""
import argparse
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_report as audit
from verify_decision import ROOT, HERE, INDEX, check, digest, match, read

SEEDS = (42, 43, 44)
ARMS = {"B0": "U1A", "U1B": "U1B", "T1C": "U1E"}
PAIRS = (("T1C", "U1B"), ("U1B", "B0"), ("T1C", "B0"))
COHORTS = {"42":[0], "43":[1], "44":[2], "补跑 43–44":[1,2], "全部 42–44":[0,1,2]}


def load(run):
    for seed in SEEDS:
        path = ROOT/run/"U1B"/f"s{seed}"
        check(path.resolve()==path and (path/"eval_dev.json").is_file(), f"Missing U1B evaluation {seed}")
    rows, old, refs, shared = audit.old.load("u001", SEEDS)
    groups = np.array([r["stem_group"] for r in rows])
    check(len(set(groups)) == 1546, "Unexpected dev stem groups")
    grouped = audit.batches()
    scores, extra = dict(B0=old["B0"], T1C=old["K3"]), []
    refs["U1B"] = []
    for i,seed in enumerate(SEEDS):
        for name in ("B0","T1C"):
            ref = refs[name][i]
            costs = audit.aggregate(list(audit.expected(ARMS[name],grouped,seed)))
            match(ref,seed=seed,layer_tokens=costs["layer_tokens"])
            ref["costs"] = costs
        s,rec = audit.load(run,"U1B",rows,shared,refs["B0"][i],grouped,seed)
        path = ROOT/run/"U1B"/f"s{seed}"
        ev = read(path/"eval_dev.json")
        rec.update(seed=seed,run_id=run,arm="U1B",sha256={
            "eval_dev.json":digest(path/"eval_dev.json"), "best.pt":ev["checkpoint_sha256"],
            **{f:ev[f.split(".")[0]+"_sha256"] for f in ("config.json","train.json","dev.npz","candidates.npz")}})
        refs["U1B"].append(rec)
        extra.append({field:value[0] for field,value in s[1].items()})
    scores["U1B"] = audit.ranks.stack(extra)
    return scores, refs, groups


def analyze(scores, resources, groups):
    n = len(groups)
    for arm,alias in ARMS.items():
        check(scores[arm]["rank"].shape == (3,n), "Unpaired scores")
        for i,seed in enumerate(SEEDS):
            rec = resources[arm][i]
            match(rec,arm=arm,seed=seed)
            dev = [h["dev"] for h in rec["history"]]
            check(len(dev)==3 and all(d["n"] == n and 0 <= d["correct"] <= n and
                  0 <= d["nll"] < np.inf and 0 <= d["brier"] <= 2 for d in dev), "Invalid candidate")
            best = max(range(3),key=lambda j:(dev[j]["correct"],-dev[j]["nll"]))
            match(rec,chosen=best+1)
            match(dev[best],correct=int((scores[arm]["rank"][i]==1).sum()))
            rec["cuts"] = audit.CUTS[audit.STEPS[alias]]
            rec["selected_step"] = rec["cuts"][best]
    result = {}
    for label,idx in COHORTS.items():
        data = {arm:{k:v[idx] for k,v in scores[arm].items()} for arm in ARMS}
        metrics, end, cost, pairs = {}, {}, {}, {}
        for arm in ARMS:
            metrics[arm] = dict(audit.ranks.metrics(data[arm]),correct=int((data[arm]["rank"]==1).sum()))
            selected = [resources[arm][i] for i in idx]
            ds = [s["history"][-1]["dev"] for s in selected]
            hits = sum(d["correct"] for d in ds)
            end[arm] = dict(correct=hits,top1=hits/(n*len(idx)),
                            **{k:sum(d[k] for d in ds)/len(idx) for k in ("nll","brier")})
            cost[arm] = dict(seconds=sum(s["train_seconds"] for s in selected),
                             **{k:sum(s["costs"][k] for s in selected) for k in
                                ("n","layer_tokens","valid_layer_tokens","forward_flops")})
        for a,b in PAIRS:
            d = audit.old.base.paired(data[b],data[a],groups)
            check(d["net"] == d["fixed"]-d["spoiled"] == metrics[a]["correct"]-metrics[b]["correct"],
                  "Inconsistent paired counts")
            d["delta_ece10"] = metrics[a]["ece10"]-metrics[b]["ece10"]
            d["endpoint_net"] = end[a]["correct"]-end[b]["correct"]
            d["endpoint_delta_pp"] = 100*d["endpoint_net"]/(n*len(idx))
            pairs[a+"−"+b] = d
        ratios = {k:cost["U1B"][k]/cost["T1C"][k] for k in cost["T1C"]}
        result[label] = dict(seeds=[SEEDS[i] for i in idx], metrics=metrics,endpoint=end,comparisons=pairs,
                             costs=cost, u1b_over_t1c=ratios)
    return result


def render(s):
    cohorts = s["cohorts"]
    lines = [f"# U1B 延长单遍与联合短循环的训练算量复核 · {s['run_id']}", "",
             f"探索性开发集分析。{s['n']} 题，{s['stems']} 个题干，均为原有开发集。"
             "B0 使用 decision01 的 K1，T1C 使用 t101 联合训练的 K3，U1B 使用延长训练的 K1。"
             "观察种子 42 后补跑了 U1B 的 43、44，因此分开列出补跑结果与三种子汇总。",""]
    for name in ("补跑 43–44","全部 42–44"):
        c = cohorts[name]
        d = c["comparisons"]["T1C−U1B"]
        lo,hi = d["ci95"]
        note = "区间包含零，无法区分两者。" if lo <= 0 <= hi else (
               "区间位于零以上，T1C 在这批题上较高。" if lo > 0 else "区间位于零以下，U1B 在这批题上较高。")
        lines.append(f"{name} 的 T1C−U1B 为 {d['delta_pp']:+.4f} 个百分点，95% 区间 [{lo:+.4f}, {hi:+.4f}]。"
                     f"{note}固定终点差 {d['endpoint_delta_pp']:+.4f} 个百分点。"
                     f"U1B 的含填充层 token 为 T1C 的 {100*c['u1b_over_t1c']['layer_tokens']:.4f}%。")
        lines.append("")
    lines += ["训练算量近似匹配。U1B 同时改变优化步数、学习率进度和样本暴露，"
              "T1C 同时改变联合目标和循环深度。此比较无法单独识别循环机制的因果效应。",
              "", "## 选中权重与固定终点", "",
              "正确数按题次合计，准确率按种子等权平均。ECE10 合并题次，按最大概率分十个等宽箱。"
              "T1C 的种子 43、44 仅保留选中轮的逐题分数，固定终点使用历史第三轮汇总，"
              "因此固定终点不计算逐题配对区间、转移及 ECE。", "",
              "|种子|组别|选中正确/题次|准确率 %|NLL|Brier|ECE10|终点正确|终点 %|终点 NLL|终点 Brier|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        for a in ARMS:
            m,e = c["metrics"][a],c["endpoint"][a]
            lines.append(f"|{name}|{a}|{m['correct']}/{m['n']}|{100*m['top1']:.4f}|{m['nll']:.6f}|"
                         f"{m['brier']:.6f}|{m['ece10']:.6f}|{e['correct']}|{100*e['top1']:.4f}|"
                         f"{e['nll']:.6f}|{e['brier']:.6f}|")
    lines += ["","按右侧对照切换到左侧方案统计改对、改错及换答。相同题干的所有问题和所有配对种子"
              "共同重采样 10,000 次，随机种子 62194。95% 区间反映题干抽样变化，"
              "未覆盖全部训练随机性，未校正选轮和多重比较。", "",
              "|种子|比较|差 pp|95% 区间|改对|改错|净增|换答|ΔNLL|ΔBrier|ΔECE10|终点净增|终点差 pp|",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        for contrast,d in c["comparisons"].items():
            lines.append(f"|{name}|{contrast}|{d['delta_pp']:+.4f}|{d['ci95']}|{d['fixed']}|{d['spoiled']}|"
                         f"{d['net']:+d}|{d['changed']}|{d['delta_nll']:+.6f}|{d['delta_brier']:+.6f}|"
                         f"{d['delta_ece10']:+.6f}|{d['endpoint_net']:+d}|{d['endpoint_delta_pp']:+.4f}|")
    lines += ["","## 候选与实际成本","","三次候选按正确数、较低 NLL、较早步骤依次选优。"
              "U1B 三次均复算逐题分数并核对选中权重，历史组使用已锁定训练记录及选中权重逐题分数。","",
              "|种子|组别|候选步|各候选正确数|各候选 NLL|选中轮|选中步|评测卡|毫秒/题|评测峰值 GiB|",
              "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    records = [(seed,a,s["resources"][a][i]) for i,seed in enumerate(SEEDS) for a in ARMS]
    for seed,a,r in records:
        tm = r["latency"][str(audit.MAIN[ARMS[a]])]
        ds = [x["dev"] for x in r["history"]]
        lines.append(f"|{seed}|{a}|{r['cuts']}|{[d['correct'] for d in ds]}|{[round(d['nll'],6) for d in ds]}|"
                     f"{r['chosen']}|{r['selected_step']}|{r['eval_card']}|{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|")
    lines += ["","完整训练成本包括选中轮之后的更新。按实际重排和批次形状重建训练账目，"
              "U1B 逐步核对微批，历史组对照训练记录的层 token 总量。前向样本按每个预算分别计。"
              "前反向 PFLOP 估计为投影和因果注意力前向乘加数的六倍，未计优化器、归一化和验证。"
              "跨卡及不同时段计时仅供参考。","",
              "|种子|组别|原样本|前向样本|微批|前向有效 token|前向含填充 token|有效层 token|含填充层 token|前反向 PFLOP|训练卡|更新秒|峰值 GiB|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,a,r in records:
        x = r["costs"]
        lines.append(f"|{seed}|{a}|{x['n']}|{x['forward_examples']}|{x['microbatch_count']}|{x['forward_valid_tokens']}|"
                     f"{x['forward_tokens']}|{x['valid_layer_tokens']}|{x['layer_tokens']}|{3e-15*x['forward_flops']:.6f}|"
                     f"{r['train_card']}|{r['train_seconds']:.3f}|{r['train_peak_gib']:.3f}|")
    lines += ["","各项为 U1B 总量除以同种子 T1C 总量。", "",
              "|种子|样本暴露比|有效层 token 比|含填充层 token 比|估算算量比|更新耗时比|",
              "|---|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        x = c["u1b_over_t1c"]
        lines.append(f"|{name}|{x['n']:.6f}|{x['valid_layer_tokens']:.6f}|{x['layer_tokens']:.6f}|"
                     f"{x['forward_flops']:.6f}|{x['seconds']:.6f}|")
    return "\n".join(lines)+"\n"


def build(run_id):
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",run_id), "Invalid run ID")
    out = ROOT/run_id/"reports"/"matched42-44"
    check(out.resolve()==out, "Symlinked output")
    if out.exists():
        raise FileExistsError(out)
    scores,resources,groups = load(run_id)
    result = dict(run_id=run_id,split="dev",seeds=list(SEEDS),n=len(groups),stems=len(set(groups)),
                  exploratory=True,lock_sha256=audit.old.LOCK_SHA,index_sha256=digest(INDEX),
                  code_sha256={p:digest(HERE/p) for p in ("compute_replication.py","compute_report.py",
                               "validation_report.py","baseline_audit.py","verify_decision.py","rank_audit.py")},
                  resources=resources,cohorts=analyze(scores,resources,groups))
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp)/"draft"
        draft.mkdir()
        report = draft/"report.md"
        report.write_text(render(result),encoding="utf8")
        result["report_sha256"] = digest(report)
        audit.ranks.write(draft/"summary.json",result)
        if out.exists():
            raise FileExistsError(out)
        draft.rename(out)
    return out/"report.md"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="u101")
    print(build(**vars(p.parse_args())))
