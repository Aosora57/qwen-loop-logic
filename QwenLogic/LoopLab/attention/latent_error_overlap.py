"""CPU-only development-set error overlaps. No model loading, ensembling or selection."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_util_report as audit
from verify_decision import ROOT,INDEX,REPO,HERE,read,digest,match,check

SEEDS = (42,43,44,45,46)
T1 = tuple(f"T1C/s{s}" for s in SEEDS)
REF = T1[0]
BUDGETS = [1,2,3]


def sources(run,arms):
    for seed,name in zip(SEEDS,T1,strict=True):
        yield name,("t101" if seed<45 else "u001"),"T1C",seed
    for arm in ("V3D","V3D2"):
        yield arm,"latent_token01",arm,42
    for arm in arms:
        yield arm,run,arm,42


def cell(run,arm,seed,rows,lock):
    path = ROOT/run/arm/f"s{seed}"
    files = ("config.json","train.json","eval_dev.json","dev.npz","best.pt")
    check(all((path/f).resolve()==path/f for f in files),"Unsafe input")
    cfg,t,ev = [read(path/name) for name in files[:3]]
    for doc in (cfg,t,ev):
        match(doc,run_id=run,arm=arm,seed=seed,deterministic=True)
    match(cfg,smoke=False,short=False,budgets=BUDGETS,selection_budget=3,joint_budgets=[1,3])
    match(t,smoke=False,short=False,updates=801,selection_k=3)
    check(len(t["history"])==3,"Wrong candidate count")
    best = max(range(3),key=lambda i:(t["history"][i]["dev"]["correct"],-t["history"][i]["dev"]["nll"]))
    match(t,chosen=best+1)
    match(ev,split="dev",n=len(rows),budgets=BUDGETS,eval_index_sha256=digest(INDEX),
          source_sha256=cfg["source_sha256"],model_sha256=cfg["model_sha256"],precision=cfg["precision"],
          validation=dict(ids_match=True,gold_match=True,finite=True,budget_order=BUDGETS))
    hashes = {f:digest(path/f) for f in files}
    for doc in (t,ev):
        match(doc,config_sha256=hashes["config.json"],checkpoint_sha256=hashes["best.pt"])
    match(ev,dev_sha256=hashes["dev.npz"],train_sha256=hashes["train.json"])
    if arm=="T1C":
        match(ev,exact_k1=True,k1_max_abs_diff=0.)
        check({k:v for k,v in cfg.items() if k not in ("run_id","seed","environment")}==lock["arms"]["T1C"],
              "T1C protocol drift")
        if seed<45:
            for name,h in hashes.items():
                check(lock["checksums"][str((path/name).relative_to(REPO))]==h,"Historical digest mismatch")
        else:
            match(cfg["environment"]["git"],sha=lock["git"])
    else:
        match(ev,exact_selected=True)
    logits = audit.load_scores(path/"dev.npz",rows,BUDGETS)
    y = np.array([r["answer"] for r in rows])
    audit.verify_score(t["history"][best]["dev"],logits[:,2],y)
    return logits.argmax(2)!=y[:,None],dict(run_id=run,arm=arm,seed=seed,chosen=best+1,sha256=hashes)


def pair(a,b):
    shared = int((a&b).sum())
    union = int((a|b).sum())
    return dict(intersection=shared,union=union,jaccard=shared/union if union else None,
                only_left=int(a.sum())-shared,only_right=int(b.sum())-shared)


def analyze(errors):
    check(all(k in errors for k in T1),"Missing historical seed")
    n = len(errors[REF])
    check(n>0 and all(a.shape==(n,3) and a.dtype==bool for a in errors.values()),"Invalid error mask")
    k3 = {k:x[:,2] for k,x in errors.items()}
    persistent = {k:x.all(1) for k,x in errors.items()}
    names = list(errors)
    # Contiguous blocks keep both symmetric matrices and both cross-type directions addressable.
    labels = [name+"/"+kind for kind in ("K3","persistent") for name in names]
    x = np.stack([*k3.values(),*persistent.values()]).astype(np.int64)
    common = x@x.T
    size = x.sum(1)
    union = size[:,None]+size[None,:]-common
    ratio = [[int(a)/int(b) if b else None for a,b in zip(aa,bb,strict=True)]
             for aa,bb in zip(common,union,strict=True)]
    def both(a,b):
        return dict(left=a,right=b,k3=pair(k3[a],k3[b]),persistent=pair(persistent[a],persistent[b]))
    main = [both(name,REF) for name in names if name not in T1]
    background = [both(a,b) for a,b in combinations(T1,2)]
    controls = [both(a,b) for a,b in (("V3D","V3D2"),*audit.CONTROLS) if a in errors and b in errors]
    return dict(n=n,primary=main,historical=background,controls=controls,
                counts={a:dict(k3=int(k3[a].sum()),persistent=int(persistent[a].sum())) for a in names},
                labels=labels,intersection=common.tolist(),union=union.tolist(),jaccard=ratio)


def fmt(j):
    return f"{j:.5f}" if j is not None else "—"


def table(rows):
    lines = ["|左侧|右侧|K3 交集|Jaccard|右独有|左独有|持续错交集|Jaccard|右独有|左独有|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in rows:
        cells = [item["left"],item["right"]]
        for field in ("k3","persistent"):
            p = item[field]
            cells.extend([p["intersection"],fmt(p["jaccard"]),p["only_right"],p["only_left"]])
        lines.append("|"+"|".join(map(str,cells))+"|")
    return lines


def render(s):
    lines = ["# 开发集错误重叠 · 短循环与隐式位置","",
             f"同序 {s['n']} 道题。K3 错题按主读出预测，持续错为同一权重的 K1、K2、K3 全部答错。"
             "Jaccard 为交集除以并集，空并集记为缺失。右独有表示从右侧换到左侧后脱离错误集合，左独有表示新增。","",
             "## 同种子主配对","",
             "V3、V4 组均为种子 42，使用各自主预算选中的权重。持续错集合缩小并不保证 K3 正确数增加。","",
             *table(s["primary"]),"","### 直接对照","",*table(s["controls"]),"",
             "## 历史种子背景","",
             "T1C 的 42–44 来自 t101，45–46 来自 u001。各对共享相同开发题和部分种子，"
             "只用于观察训练随机性下的错题重叠，不合并预测、不取代同种子主配对。","",
             *table(s["historical"]),"","### 历史 K3 错题与持续错的交叉重叠","",
             "行取 K3 错题，列取持续错。每格为交集题数及 Jaccard。","",
             "|K3 / 持续错|"+"|".join(map(str,SEEDS))+"|","|---|"+"---:|"*len(SEEDS)]
    offset = len(s["counts"])
    for i,seed in enumerate(SEEDS):
        cells = [f"{s['intersection'][i][j]} / {fmt(s['jaccard'][i][j])}" for j in range(offset,offset+5)]
        lines.append(f"|{seed}|"+"|".join(cells)+"|")
    lines += ["","## 各组规模","","|模型|K3 错题|持续错|","|---|---:|---:|"]
    lines += [f"|{name}|{v['k3']}|{v['persistent']}|" for name,v in s["counts"].items()]
    lines += ["","完整跨组、跨种子及跨集合矩阵见 summary.json，行列顺序均为 labels。"]
    return "\n".join(lines)+"\n"


def build(run_id,arms,tag):
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",v) for v in (run_id,tag)) and
          len(set(arms))==len(arms) and set(arms)<=set(audit.ARMS),"Invalid request")
    out = ROOT/run_id/"reports"/tag
    check(out.resolve()==out and not out.exists(),"Unsafe or existing destination")
    rows = audit.ranks.report.index_rows("dev")
    check(len(rows)==len({r["example_id"] for r in rows})==1562,"Invalid dev index")
    lock = audit.old.locked(ROOT)
    errors,inputs = {},{}
    for name,run,arm,seed in sources(run_id,arms):
        errors[name],inputs[name] = cell(run,arm,seed,rows,lock)
    result = dict(run_id=run_id,tag=tag,split="dev",seed=42,inputs=inputs,lock_sha256=audit.old.LOCK_SHA,
                  index_sha256=digest(INDEX),code_sha256={name:digest(HERE/name) for name in
                  ("latent_error_overlap.py","latent_util_report.py","verify_decision.py","validation_report.py")},
                  **analyze(errors))
    check(result["counts"][REF]["k3"]==542 and result["counts"]["V3D"]["k3"]==546,"Seed 42 reference drift")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        draft = Path(temp)/"draft"
        draft.mkdir()
        (draft/"report.md").write_text(render(result),encoding="utf8")
        result["report_sha256"] = digest(draft/"report.md")
        audit.ranks.write(draft/"summary.json",result)
        check(not out.exists(),"Destination collision")
        draft.rename(out)
    return out/"report.md"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_util_train01")
    p.add_argument("--arms",nargs="+",choices=audit.ARMS,required=True)
    p.add_argument("--tag",default="overlap42")
    print(build(**vars(p.parse_args())))
