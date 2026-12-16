"""Matched early/late latent visibility with direct suffix access to text intact."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

if __name__=="__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",TOKENIZERS_PARALLELISM="false")
    if "--report" in sys.argv:
        os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import latent_bottleneck_replay as base
from latent_bottleneck_replay import diag,dt,probe,mech,check,digest,match,read
from latent_util_report import verify_card

CUT = "latent_route01"
ROUTES = dict(causal=(0,28),all_out=(0,0),early=(0,10),late=(10,28))
COUNT = dict(causal=36,all_out=0,early=18,late=18)


def masks(pos,width):
    """Keep the exact original causal mask except for suffix-to-latent edges."""
    causal = diag.lm.causal_mask(pos,width,8)
    col = torch.arange(width+8,device=pos.device)
    relative = col[None,:]-diag.lm.starts(pos)[:,None]
    blocked = (relative>=8)[:,:,None] & ((relative>=0)&(relative<8))[:,None,:]
    return causal,causal & ~blocked[:,None]


def private_replay():
    """Use the unchanged layer-switch hooks and GPU runner with private bindings."""
    spec = importlib.util.spec_from_file_location("_v4_text_routes",base.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROUTES,module.masks = ROUTES,masks
    module.replay = lambda net,ds,roles,archive:replay(module.forward,net,ds,archive)
    def inventory(arm):
        origin,data,stamp = base.inventory(arm)
        stamp["code"][Path(__file__).name] = digest(Path(__file__))
        return origin,data,stamp
    module.inventory = inventory
    return module


def checked_forward(forward,net,x,pos,route,reference):
    # base.forward verifies the actual layer order. Check every mask passed to SDPA
    # independently against the archived causal/all_out construction, before mutation.
    lo,hi = ROUTES[route]
    original = F.scaled_dot_product_attention
    seen = []
    def verify(*args,**kwargs):
        layer = diag.CALLS[len(seen)]
        allowed = lo<=layer<hi
        target = reference["causal" if allowed else "all_out"]
        seen.append((kwargs["attn_mask"]==target).all())
        return original(*args,**kwargs)
    F.scaled_dot_product_attention = verify
    try:
        z = forward(net,x,pos,route)[0]
    finally:
        F.scaled_dot_product_attention = original
    check(len(seen)==36 and bool(torch.stack(seen).all()) and
          sum(lo<=i<hi for i in diag.CALLS)==COUNT[route],"SDPA route mismatch")
    return z


@torch.no_grad()
def replay(forward,net,ds,archive):
    batches,y,_ = ds
    scores = {name:torch.empty(len(y),4,device=y.device) for name in ROUTES}
    with dt.autocast_ctx(y.device):
        for j,(x,pos,ix) in enumerate(batches,1):
            ref = {name:diag.blocked(name,pos,torch.zeros_like(x)) for name in ("causal","all_out")}
            for name in ROUTES:
                scores[name][ix] = checked_forward(forward,net,x,pos,name,ref)
            if j%6==0:
                print("batches",j,"of",len(batches),flush=True)
    result = dict(archive,**{k:v.cpu().numpy() for k,v in scores.items()})
    for name in ("causal","all_out"):
        check(np.array_equal(result[name],archive[name]),"Full control drift: "+name)
    check(all(np.isfinite(result[name]).all() for name in ROUTES),"Nonfinite scores")
    return result,dict(checked_calls=36*len(ROUTES)*len(batches),controls_exact=["causal","all_out"],
                       matched_examples=len(y),visible_calls=COUNT)


def load(run_id,arm):
    cut,prior = base.load(CUT,arm)
    out = dt.tr.run_dir(run_id,arm,42)
    check(out.resolve()==out,"Unsafe input path")
    meta = read(out/"summary.json")
    match(meta,run_id=run_id,arm=arm,seed=42,k=3,n=1562,split="dev",backend="MATH",calls=list(diag.CALLS),
          routes={name:list(bounds) for name,bounds in ROUTES.items()},scores_sha256=digest(out/"scores.npz"),
          code={**prior["code"],Path(__file__).name:digest(Path(__file__))},
          **{key:prior[key] for key in ("source","reference_run","reference_sha256","mechanism_sha256","index_sha256")})
    check(meta["card"]["physical_index"] in (4,5,6,7),"Wrong card")
    verify_card(dict(meta["environment"],physical_card=meta["card"]))
    check(base.rank.report._environment(meta["environment"])==base.rank.report._environment(prior["environment"]),
          "Incompatible runtime")
    match(meta["proof"],checked_calls=36*36*4,controls_exact=["causal","all_out"],matched_examples=1562,
          visible_calls=COUNT)
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for key in ("ids","groups","gold",*base.CONTROLS):
        check(np.array_equal(data[key],cut[key]),"Control or axis drift "+key)
    for name in ("early","late"):
        z = data[name]
        check(z.dtype==np.float32 and z.shape==(1562,4) and np.isfinite(z).all(),"Invalid logits")
        data["cut_"+name] = cut[name]
    return data,dict(keep=meta,cut=prior)


def analyze(samples):
    ref = samples["V3D"]
    gold,groups = ref["gold"],ref["groups"]
    values,pairs,diffs = {},[],{}
    for arm,data in samples.items():
        check(all(np.array_equal(ref[k],data[k]) for k in ("ids","groups","gold")),"Unpaired examples")
        p = arm+"/"
        for key in (*ROUTES,"cut_early","cut_late"):
            values[p+key] = data[key]
        pairs += [(p+a,p+b) for a,b in (("late","early"),("late","causal"),("early","causal"),
                  ("all_out","causal"),("cut_late","cut_early"))]
        diffs[arm] = (p+"late",p+"early",p+"cut_late",p+"cut_early")
    hits = {k:z.argmax(1)==gold for k,z in values.items()}
    counts = {k:np.bincount(z.argmax(1),minlength=4).tolist() for k,z in values.items()}
    return dict(metrics=probe.statistics(values,gold),predictions=counts,paired=probe.compare(values,gold,groups,pairs),
                interaction=mech.difference(hits,groups,diffs))


def render(s):
    lines = ["# 保留原文时的隐式读取时段对照","",
             "冻结种子 42，开发集 K3。九个后缀位置全程可直接读取原文。early 只在零基层 0–9 开放对八个隐式行的读取，"
             "late 只在 10–27 层开放。计入循环后各开放 18 次。causal 全开，all_out 全关。"
             "原文、隐式行及后缀内部保留因果约束。cut_ 前缀取自 latent_route01，后缀全程无法直接读取原文。","",
             "均使用 SDPA MATH。新回放逐次核对全部掩码，causal 和 all_out 的 1,562 题四项分数均逐值匹配归档。"
             "先前写入后缀的状态仍可向后传播。单种子冻结干预不能替代训练结果或证明机制分工。","",
             "## 保留原文与切断原文的效应差","",
             "按同一题干组同步重采样 10,000 次，种子 62194。效应差为保留时的 late − early 再减去切断时的 late − early。"
             "区间不包含训练随机性，未校正开发集选择及多重比较。","",
             "|组|保留差 pp|切断差 pp|差中差 pp|95% 区间|","|---|---:|---:|---:|---|"]
    paired = {r["left"]:r for r in s["paired"] if r["right"].endswith("early")}
    for arm,r in s["interaction"].items():
        keep,cut = [paired[arm+"/"+k]["delta_pp"] for k in ("late","cut_late")]
        lines.append(f"|{arm}|{keep:+.4f}|{cut:+.4f}|{r['delta_pp']:+.4f}|{r['ci95']}|")
    lines += ["","## 分数与预测选项","","|组与时段|正确|准确率 %|NLL|Brier|A|B|C|D|","|"+"---|"*9]
    for k,m in s["metrics"].items():
        counts = "|".join(map(str,s["predictions"][k]))
        lines.append(f"|{k}|{m['correct']}|{100*m['top1']:.4f}|{m['nll']:.5f}|{m['brier']:.5f}|{counts}|")
    return "\n".join(lines+["","## 同题配对","",*probe.table(s["paired"])])+"\n"


def run(run_id,arm):
    path = dt.tr.run_dir(run_id,arm or "V3D",42)
    out = path.parents[1]/"reports/dev42"
    check(run_id not in (CUT,base.ARCHIVE,base.SOURCE,"latent_token01","reference") and path.resolve()==path
          and out.resolve()==out and not out.exists(),"Unsafe output")
    if arm:
        check(not path.exists(),"Existing run")
        return private_replay().run(run_id,arm,path)
    records = {a:load(run_id,a) for a in mech.ARMS}
    s = analyze({a:data for a,(data,_) in records.items()})
    s.update(run_id=run_id,cut_run=CUT,metadata={a:meta for a,(_,meta) in records.items()})
    print(probe.publish(out,s,render(s),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_rctrl01")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--arm",choices=mech.ARMS)
    modes.add_argument("--report",action="store_true")
    args = p.parse_args()
    run(args.run_id,args.arm)
