"""CPU-only after18 specificity checks. Keep all recipient/donor pairs fixed."""
import argparse
import os
from pathlib import Path
import re
import sys

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import latent_repeat_swap as replay
from verify_decision import ROOT,check,digest

KINDS = ("random","different")
REPEAT = "latent_rswap01"


def strata(lengths,gold):
    # A tie at a cut stays in the lower bin, even when quintile sizes differ.
    cuts = np.quantile(lengths,[.2,.4,.6,.8],method="inverted_cdf")
    return cuts,5*gold+np.searchsorted(cuts,lengths,side="left")


def frequencies(group,target):
    table = np.zeros((20,4),dtype=np.int64)
    np.add.at(table,(group,target),1)
    freq = table[group]/table[group].sum(1,keepdims=True)
    return table,freq


def effects(native,swapped,gold,target,freq,different):
    def prob(z):
        z = z.astype(np.float64)
        e = np.exp(z-z.max(1,keepdims=True))
        return e/e.sum(1,keepdims=True)
    row = np.arange(len(gold))
    old,new = native.argmax(1),swapped.argmax(1)
    one = np.eye(4)
    result = dict(toward=(new==target)&(old!=target),away=(new!=target)&(old==target))
    for key,delta in (("prob",prob(swapped)-prob(native)),("net",one[new]-one[old])):
        observed = delta[row,target]
        expected = (freq*delta).sum(1)
        result.update({key:observed,key+"_expected":expected,key+"_adjusted":observed-expected})
        if different:
            check((gold!=target).all(),"Different-label donor shares recipient label")
            other = ((1.-one[gold]-one[target])*delta).sum(1)/2
            result.update({key+"_other":other,key+"_excess":observed-other})
    return result


def analyze(data):
    check(tuple(sorted(data)) in ((42,),(42,43,44)),"Expected seed 42 or all three seeds")
    ref = data[42]
    for d in data.values():
        check(all(np.array_equal(d[k],ref[k]) for k in replay.COMMON),"Mismatched donor or sample axes")
        replay.s.controls(d["scores"],d["native"])
    y,g,length = ref["gold"],ref["groups"],ref["lengths"]
    cuts,group = strata(length,y)
    point = replay.s.POINTS.index("after18")
    counts,rows,columns,entries = {},[],[],[]
    for kind in KINDS:
        j = replay.s.swap.KINDS.index(kind)
        donors = ref["donors"][j]
        check(((donors>=0)&(donors<len(y))).all() and (g!=g[donors]).all(),"Invalid donor")
        target = y[donors]
        table,freq = frequencies(group,target)
        counts[kind] = table.tolist()
        for i,mode in enumerate(replay.s.MODES):
            vectors = {seed:effects(d["native"],d["scores"][point,j,i],y,target,freq,kind=="different")
                       for seed,d in data.items()}
            for seeds in replay.SETS:
                if not set(seeds)<=data.keys():
                    continue
                stats = {}
                for key in vectors[42]:
                    x = np.mean([vectors[seed][key] for seed in seeds],axis=0)
                    stats[key] = dict(pp=float(100*x.mean()))
                    if key in ("net","toward","away"):
                        stats[key]["count"] = float(x.sum())
                    entries.append(stats[key])
                    columns.append(x)
                rows.append(dict(kind=kind,mode=mode,seeds=list(seeds),effect=stats))
    for entry,ci in zip(entries,replay.s.swap.bootstrap(g,columns),strict=True):
        entry["ci95_pp"] = (100*ci).round(6).tolist()
    assignments = replay.s.swap.assignment_stats(length,g,y,ref["donors"])
    return dict(point="after18",n=len(y),stems=len(np.unique(g)),quintile_cuts=cuts.tolist(),
                strata_index="5 * recipient gold (0..3) + length bin (0..4), equal cut goes left",
                donor_label_counts=counts,assignments={k:assignments[k] for k in KINDS},
                bootstrap=dict(seed=62194,draws=10000,unit="recipient stem",fixed_donors=True),rows=rows)


def render(s):
    lines = ["# V42B · 交换后是否更偏向供体答案","",
             f"K3 开发集 {s['n']} 题。零基第 18 层输出后只交换 R1–7，保留受体 R8。"
             "direct 直接替换，norm 逐行匹配受体范数。先看按长度近邻、配对不看标签的 random，再看异标签 different。",
             "", "概率变化为交换后减原生。净转入率为新选供体真值的比例减去原先选中后转出的比例，分母均为全部受体。"
             "各项以百分点计。分组参照按受体真值和受体长度五分位计算供体标签频率，"
             f"长度切点 {s['quintile_cuts']}，等于切点归较短一组。重复供体按实际使用次数计入。"
             "对每道题用本组供体标签频率加权四项变化，实际变化减去该期望即校正值。"
             "异标签另减去两个既非受体真值又非供体真值的选项变化均值。","",
             "先逐题平均所列种子，再按受体题干同步重抽 10,000 次（62194）。括号内为 95% 条件区间。"
             "固定供体、分组与标签频率，未重抽供体或种子。种子 42 用于筛选，多种子报告另列 43 和 44 的复验。"
             "同组期望是描述性参照，未消除所有配对依赖。结果不能单独证明模型会推理。"]
    def fmt(e):
        a,b = e["ci95_pp"]
        return f"{e['pp']:+.3f} ({a:+.3f}, {b:+.3f})"
    for kind in KINDS:
        a = s["assignments"][kind]
        extra = kind=="different"
        lines.extend(["",f"## {kind}","",
            f"使用 {a['unique_used']} 道不同供体题，复用 {a['reused']} 道，单个供体最多使用 {a['max_uses']} 次。"
            f"同标签 {a['same_label']} 对，等长 {a['equal_length']} 对。","",
            "|方式|种子|供体 ΔP|校正 ΔP|净转入率|校正净转入率|"+("ΔP 减其他|净转入减其他|" if extra else ""),
            "|"+"---|"*(8 if extra else 6)])
        keys = ["prob","prob_adjusted","net","net_adjusted"]+(["prob_excess","net_excess"] if extra else [])
        for r in s["rows"]:
            if r["kind"]==kind:
                fields = [r["mode"],",".join(map(str,r["seeds"]))]+[fmt(r["effect"][key]) for key in keys]
                lines.append("|"+"|".join(fields)+"|")
    return "\n".join(lines)+"\n"


def build(run_id,seeds):
    check(seeds in ([42],[42,43,44]),"Specify --seeds 42 or --seeds 42 43 44")
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*",run_id) and
          run_id not in (REPEAT,replay.ANCHOR,replay.SOURCE,"reference"),"Unsafe run")
    out = ROOT/run_id/"reports"/("dev42" if len(seeds)==1 else "dev42-44")
    check(out.resolve()==out and not out.exists(),"Unsafe or existing output")
    if len(seeds)==1:
        sample,meta = replay.anchor()
        data,sources = {42:sample},{"42":meta}
    else:
        data,sources = replay.checked(REPEAT)
    check(sorted(data)==seeds,"Wrong seeds")
    result = analyze(data)
    result.update(run_id=run_id,seeds=seeds,sources=sources,script_sha256=digest(Path(__file__)),
                  validation_sha256=digest(Path(replay.__file__)))
    return out,result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_specific01")
    p.add_argument("--seeds",nargs="+",required=True,type=int)
    args = p.parse_args()
    path,summary = build(args.run_id,args.seeds)
    print(replay.s.route.probe.publish(path,summary,render(summary),{}))
