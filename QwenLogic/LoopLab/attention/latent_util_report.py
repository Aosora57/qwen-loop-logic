"""V4 frozen audit of seed-42 main and auxiliary outputs. CPU-only, dev-only."""
import argparse
import math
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
import latent_token_report as v3
from latent_token_report import cost,old,ranks,ROOT,REPO,INDEX,HERE,check,digest,match,read
from latent_probe import intervals

ARMS = ("V41A","V41T","V42B","V42U","V42A","V42T")
AUX = ("V41A","V41T")
LATENT = ("V41A","V42B","V42A")
CLASSIFIER = (*AUX,"V42A","V42T")
CONTROLS = (("V41A","V41T"),("V42A","V42T"),("V42B","V42U"))
KS = (1,2,3)
BASE = 596049920
# Historical V4 source validation only. Card 3 is retained for earlier runs.
SOURCE_CARDS = {
    3: "GPU-7b6ec12a-3f3a-ca59-5a19-97f0e8217406",
    4: "GPU-9f0d8193-4669-b45d-d421-ca204276a14d",
    5: "GPU-a18330a1-be5b-9582-9c0c-582e502f57a7",
    6: "GPU-7ee67ea4-05bd-9ae4-a6dc-f7477d60b43c",
    7: "GPU-cfd8bef3-de57-3508-201d-d16f0d7dc29f",
}


def verify_card(env):
    card = env.get("physical_card")
    check(isinstance(card,dict),"Missing physical card")
    index = card.get("physical_index")
    check(type(index) is int and index in SOURCE_CARDS,"Unexpected physical index")
    check(card.get("uuid")==env.get("visible_devices_env")==SOURCE_CARDS[index],"Physical card UUID mismatch")


def decision(net):
    return "禁止扩种" if net<=0 else "仅复核，暂不扩种" if net<8 else "优先考虑复验，仍需核对对照"


def overlap(a,b):
    union = int((a|b).sum())
    return float((a&b).sum()/union) if union else None


def comparisons(values,arms):
    pairs = []
    def add(a,b):
        if a in values and b in values and (a,b) not in pairs:
            pairs.append((a,b))
    add("T1C@3","B0@1")
    for name in ("V3D",*arms):
        for k in KS:
            left = f"{name}@{k}"
            add(left,f"T1C@{k}")
            if name!="V3D":
                add(left,f"V3D@{k}")
            if name in AUX:
                add(f"{name}.aux@{k}",left)
        add(f"{name}@3",f"{name}.init")
        add(f"{name}@3","B0@1")
    for a,b in CONTROLS:
        for k in KS:
            add(f"{a}@{k}",f"{b}@{k}")
            add(f"{a}.aux@{k}",f"{b}.aux@{k}")
    for name in ("T1C","V3D",*arms,*(a+".aux" for a in AUX)):
        for hi,lo in ((3,1),(3,2),(2,1)):
            add(f"{name}@{hi}",f"{name}@{lo}")
    return pairs


def analyze(values,gold,groups,arms):
    """All margins and changes share the same ordered item and stem axes."""
    check(len(groups)==len(gold),"Unpaired dev rows")
    scores = {name:ranks.rank_scores(x,gold) for name,x in values.items()}
    hits = {name:s["rank"]==1 for name,s in scores.items()}
    metrics = {key:dict(ranks.metrics(s),correct=int(hits[key].sum())) for key,s in scores.items()}
    pairs,interactions,persistent = {},{},{}
    requests = []
    for a,b in comparisons(values,arms):
        diff = hits[a].astype(int)-hits[b]
        result = ranks.transitions(scores[b],scores[a])
        result.update(net=int(diff.sum()),error_jaccard=overlap(~hits[a],~hits[b]),
                      delta_ece10=metrics[a]["ece10"]-metrics[b]["ece10"])
        check(result["net"]==result["fixed"]-result["spoiled"],"Invalid paired transition")
        pairs[a+"−"+b] = result
        requests.append((result,diff))
    for a,b in CONTROLS:
        if a not in arms or b not in arms:
            continue
        for k in KS:
            delta = ((hits[f"{a}@{k}"].astype(int)-hits[f"V3D@{k}"])-
                     (hits[f"{b}@{k}"].astype(int)-hits[f"T1C@{k}"]))
            item = dict(net=int(delta.sum()),delta_pp=float(delta.mean()*100))
            interactions[f"({a}−V3D)−({b}−T1C) K{k}"] = item
            requests.append((item,delta))
    masks = {}
    for a in ("T1C","V3D",*arms,*(k+".aux" for k in arms if k in AUX)):
        lo,mid,deep = (hits[f"{a}@{k}"] for k in KS)
        wrong = ~(lo|mid|deep)
        masks[a] = wrong
        base = masks["T1C"]
        change = base.astype(int)-wrong
        item = dict(all_wrong=int(wrong.sum()),all_correct=int((lo&mid&deep).sum()),
                    escaped=int((base&~wrong).sum()),new_wrong=int((~base&wrong).sum()),
                    fixed_at_k3=int((base&deep).sum()),shared=int((base&wrong).sum()),
                    jaccard=overlap(base,wrong),net=int(change.sum()),delta_pp=float(change.mean()*100),
                    b0=old.base.decompose(old.base.combination(hits["B0@1"],lo,deep)))
        persistent[a] = item
        requests.append((item,change))
    for (item,_),bounds in zip(requests,intervals([diff for _,diff in requests],groups),strict=True):
        item["ci95"] = bounds
    gate = {}
    for arm in arms:
        delta = pairs[f"{arm}@3−T1C@3"]["net"]
        gate[arm] = dict(delta=delta,eligible=delta>0,priority=delta>=8,decision=decision(delta))
    return dict(metrics=metrics,pairs=pairs,persistent=persistent,interactions=interactions,gate=gate),masks


def load_scores(path,rows,budgets):
    with np.load(path,allow_pickle=False) as f:
        ids,y,z = f["ids"],f["gold"],f["logits"]
    check(ids.shape==y.shape==(len(rows),) and y.dtype.kind in "iu" and z.dtype==np.float32,
          "Invalid dev array format")
    ranks.report.validate_score_arrays(ids,y,z,rows,list(budgets))
    return z


def verify_score(metrics,z,y):
    s = ranks.rank_scores(z,y)
    hit = s["rank"]==1
    match(metrics,n=len(y),correct=int(hit.sum()))
    check(abs(metrics["pct"]-100*hit.mean())<.000101 and
          all(abs(metrics[k]-s[k].mean())<=3e-6 for k in ("nll","brier")),"Candidate metrics mismatch")


def verify_candidates(t,path,rows,main):
    y = np.array([r["answer"] for r in rows])
    with np.load(path,allow_pickle=False) as f:
        z = f["logits"]
        check(np.array_equal(f["gold"],y) and np.array_equal(f["ids"],[r["example_id"] for r in rows])
              and np.array_equal(f["steps"],v3.CUTS) and int(f["budget"])==3 and
              z.shape==(len(y),3,4) and z.dtype==np.float32,"Candidate alignment")
    best,chosen = (-1,-np.inf),0
    for i,item in enumerate(t["history"]):
        verify_score(item["dev"],z[:,i],y)
        criterion = item["dev"]["correct"],-item["dev"]["nll"]
        match(item,selected=criterion>best)
        if criterion>best:
            best,chosen = criterion,i+1
    match(t,chosen=chosen,chosen_step=v3.CUTS[chosen-1])
    check(np.array_equal(main,z[:,chosen-1]),"Selected K3 replay mismatch")


def ledger(t,cfg,batches):
    arm = cfg["arm"]
    latent,linear = arm in LATENT,arm in CLASSIFIER
    match(t,updates=801,selection_k=3,smoke=False,short=False,micro_scale=1.,train_tokens=2492412)
    match(t["master"],dtype="float32",verified=True)
    check((t["master"]["token_index"] is not None)==latent,"Wrong token group")
    steps = t["steps"]
    expect = v3.expected_steps("V3D",batches,42) if latent else cost.expected("U1E",batches,42)
    for step,want in zip(steps,expect,strict=True):
        lr = want.pop("lr")
        match(step,**want,partition_k=0,recompute_layer_tokens=want["layer_tokens"]*int(cfg["checkpoint"]),
              recompute_flops=want["forward_flops"]*int(cfg["checkpoint"]))
        check(math.isclose(step["lr"],lr,rel_tol=1e-9) and 0<step["loss"]<np.inf and
              0<=step["grad_norm"]<np.inf,"Step learning rate, loss or gradient")
        check(0<step["aux_ce"]<np.inf if arm in AUX else step["aux_ce"]==0,"Auxiliary objective")
    totals = cost.aggregate(steps)
    match(t,**totals)
    check(len(t["history"])==3,"Missing epoch")
    for ep,h in enumerate(t["history"],1):
        part = steps[267*(ep-1):267*ep]
        match(h,epoch=ep,start_step=267*(ep-1)+1,end_step=267*ep,**cost.aggregate(part))
        check(0<h["peak"]<np.inf and 0<h["seconds"]<np.inf,"Missing training measurements")
    match(t,total_seconds=round(sum(h["seconds"] for h in t["history"]),4),
          peak_gib=max(h["peak"] for h in t["history"]))
    for k in ("recompute_layer_tokens","recompute_flops"):
        totals[k] = sum(s[k] for s in steps)
    totals["aux_ce"] = sum(s["aux_ce"]*s["n"] for s in steps)/totals["n"]
    for field in ("classifier_grad","classifier_grad_clipped","classifier_update"):
        keys = ["weight","bias"] if linear else []
        check(all(set(s[field])==set(keys) for s in steps),"Classifier optimizer membership")
        totals[field] = {}
        for key in keys:
            values = np.array([s[field][key] for s in steps])
            check(np.isfinite(values).all() and values.min()>=0 and values.max()>0,"Inactive classifier")
            totals[field][key] = dict(mean=float(values.mean()),maximum=float(values.max()),active=int((values>0).sum()))
    if latent:
        for field in ("token_grad","token_grad_clipped","token_update","token_bf16_changed"):
            x = np.array([s[field] for s in steps])
            check(x.shape==(801,8) and np.isfinite(x).all() and x.min()>=0 and
                  (x.max(0)>0).all() and (field!="token_bf16_changed" or x.max()<=1),"Token update trace")
            totals[field] = dict(mean=x.mean(0).tolist(),active=(x>0).sum(0).tolist())
    return totals


def spec(arm):
    n = 8 if arm in LATENT else 0
    kind = "answer" if arm in AUX else "mean_linear" if arm in CLASSIFIER else "last_lm"
    return dict(cost.strategy("R3B"),budgets=list(KS),window=old.joint.WINDOW,n_tokens=n,token_rows=n,
                token_trainable=bool(n),token_init="I1" if n else "none",
                pool_source="latent" if n else "text",readout=kind,aux_weight=.1 if arm in AUX else 0.)


def classifier_init():
    import hashlib
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        layer = torch.nn.Linear(1024,4,bias=True,dtype=torch.float32,device="cpu")
    return {k:hashlib.sha256(p.detach().numpy().tobytes()).hexdigest() for k,p in layer.named_parameters()}


def verify_protocol(run,arm,cfg,t,ev,shared,reference,init,files):
    policy = spec(arm)
    n = policy["n_tokens"]
    extra = n*1024 + 4100*(arm in CLASSIFIER)
    names = (["reasoning_tokens"] if n else [])+(["classifier.weight","classifier.bias"] if arm in CLASSIFIER else [])
    match(cfg,**policy,arm_spec=policy,tied_embeddings=True,mode="causal",trainable_tensors=310+len(names),
          projection_width=None,new_param_names=names,classifier_init=classifier_init() if arm in CLASSIFIER else {})
    check(isinstance(cfg["checkpoint"],bool),"Missing recomputation setting")
    if n:
        check(cfg["initialization"]==init,"Different V3D token initialization")
    else:
        import hashlib
        match(cfg["initialization"],sha256=hashlib.sha256(b"").hexdigest(),dtype="float32",row_norm=[],rms=0.)
    match(cfg["data"],train=12126,dev=1562,train_tokens=2492412,manifest=shared["validation"]["manifest"])
    keys = ("epochs lr weight_decay warmup_frac grad_clip optimizer schedule dtype loss micro_scale "
            "microbatch_token_budget optimizer_fused budget_sampling").split()
    hp = {k:reference["hyperparameters"][k] for k in keys}
    match(cfg,hyperparameters=dict(hp,schedule_steps=801,selection_steps=v3.CUTS))
    for obj in (cfg,t,ev):
        match(obj,run_id=run,arm=arm,seed=42,params=BASE+extra,new_params=extra,head="letter",
              deterministic=True,checkpoint=cfg["checkpoint"],initialization=cfg["initialization"])
    for obj in (cfg,t):
        match(obj,smoke=False,short=False,base_params=BASE,gate_path="P0")
    src = reference["source_sha256"].copy()
    for file in ("preservation_timing.py","compute_train.py","latent_token_model.py","latent_token_train.py",
                 "latent_util_model.py","latent_util_train.py"):
        src[str((HERE/file).relative_to(REPO))] = digest(HERE/file)
    for obj in (cfg,ev):
        match(obj,budgets=list(KS),model_sha256=shared["validation"]["model"],source_sha256=src,
              precision=shared["protocol"]["precision"])
        env = obj["environment"]
        check(ranks.report._environment(env)==shared["protocol"]["environment"],"Precision or runtime drift")
        verify_card(env)
    for obj in (t,ev):
        match(obj,config_sha256=files["config.json"],checkpoint_sha256=files["best.pt"],
              candidates_sha256=files["candidates.npz"])
    full = 328887+n*1562
    match(ev,split="dev",n=1562,exact_selected=True,device=t["device"],eval_index_sha256=digest(INDEX),
          train_sha256=files["train.json"],dev_sha256=files["dev.npz"],initial_sha256=files["initial.npz"],
          validation=dict(ids_match=True,gold_match=True,budget_order=list(KS),finite=True),
          valid_tokens=323547+n*1562,padded_tokens=full,layer_tokens={str(k):full*(28+4*(k-1)) for k in KS})
    check(set(ev["latency"])=={"1","2","3"},"Missing timing")
    for tm in ev["latency"].values():
        cost.require_timing(tm,1562)
    match(ev,peak_gib=max(v["peak_gib"] for v in ev["latency"].values()))
    if arm in AUX:
        match(ev,aux_dev_sha256=files["aux_dev.npz"])
    else:
        check(not ({"aux_dev_sha256","aux_scores"}&set(ev)),"Unexpected auxiliary readout")
    check(set(t["new_param_grads"])==set(t["new_param_delta"])==set(names) and
          all(0<t[k][name]<np.inf for k in ("new_param_grads","new_param_delta") for name in names),
          "Inactive new parameter")
    match(t["master"],tensor_count=cfg["trainable_tensors"],copy="per_tensor")
    for row in t["history"]:
        hashes = row["classifier_sha256"]
        check(set(hashes)==set(cfg["classifier_init"]) and all(
            re.fullmatch("[0-9a-f]{64}",v) and v!=cfg["classifier_init"][k] for k,v in hashes.items()),
            "Unchanged classifier")
        match(t["steps"][row["end_step"]-1],classifier_sha256=hashes)
    selected = t["history"][t["chosen"]-1]
    match(ev,classifier_sha256=selected["classifier_sha256"],tokens=selected["tokens"])


def load_cell(run,arm,rows,shared,batches,reference,init):
    folder = ROOT/run/arm/"s42"
    names = ["config.json","train.json","eval_dev.json","dev.npz","best.pt","initial.npz","candidates.npz"]
    if arm in AUX:
        names.append("aux_dev.npz")
    check(all((folder/name).resolve()==folder/name for name in names),"Unsafe input")
    files = {name:digest(folder/name) for name in names}
    cfg,t,ev = (read(folder/name) for name in names[:3])
    totals = ledger(t,cfg,batches)
    match(t,**{k:totals[k] for k in ("recompute_layer_tokens","recompute_flops")})
    verify_protocol(run,arm,cfg,t,ev,shared,reference,init,files)
    z = load_scores(folder/"dev.npz",rows,KS)
    verify_candidates(t,folder/"candidates.npz",rows,z[:,2])
    values = {f"{arm}@{k}":z[:,k-1] for k in KS}
    y = np.array([r["answer"] for r in rows])
    if arm in AUX:
        aux = load_scores(folder/"aux_dev.npz",rows,KS)
        for k in KS:
            verify_score(ev["aux_scores"][str(k)],aux[:,k-1],y)
            values[f"{arm}.aux@{k}"] = aux[:,k-1]
    with np.load(folder/"initial.npz",allow_pickle=False) as f:
        iz = f["logits"]
        check(np.array_equal(f["ids"],[r["example_id"] for r in rows]) and np.array_equal(f["gold"],y)
              and int(f["budget"])==3 and iz.shape==(len(y),4) and iz.dtype==np.float32,"Initial output alignment")
    diff = np.abs(iz-z[:,2])
    effect = ev["initial_effect"]
    match(effect,n=len(y),k=3,repeat_max_abs_diff=0.,changed_logits=int((diff>0).sum()),
          max_abs_diff=float(diff.max()),changed_answers=int((iz.argmax(1)!=z[:,2].argmax(1)).sum()))
    verify_score(effect["normal"],z[:,2],y)
    verify_score(effect["initial"],iz,y)
    if arm in LATENT:
        values[arm+".init"] = iz
    else:
        check(np.array_equal(iz,z[:,2]),"Text-only reset changed scores")
    rec = dict(arm=arm,run_id=run,sha256=files,new_params=cfg["new_params"],chosen=t["chosen"],history=t["history"],
               checkpoint=cfg["checkpoint"],costs=totals,train_seconds=t["total_seconds"],train_peak_gib=t["peak_gib"],
               eval_card=ev["environment"]["physical_card"]["physical_index"],latency=ev["latency"],
               train_card=cfg["environment"]["physical_card"]["physical_index"],tokens=ev["tokens"],effect=effect,
               init=cfg["initialization"],classifier_init=cfg["classifier_init"],classifier_sha256=ev["classifier_sha256"],
               new_param_delta=t["new_param_delta"],new_param_grads=t["new_param_grads"])
    return values,rec


def load(run,arms):
    rows,archive,prior,shared = old.load("u001",[42])
    batches = cost.batches()
    resources = {}
    values = {}
    for name,source,arm,ks,alias in (("B0","decision01","B0",[1],"U1A"),("T1C","t101","T1C",KS,"U1E")):
        rec = prior[name][0]
        rec["costs"] = cost.aggregate(list(cost.expected(alias,batches,42)))
        match(rec,layer_tokens=rec["costs"]["layer_tokens"])
        resources[name] = rec
        path = ROOT/source/arm/"s42/dev.npz"
        check(digest(path)==rec["sha256"]["dev.npz"],"Reference archive changed")
        z = load_scores(path,rows,ks)
        for k in ks:
            key = "B0" if name=="B0" else f"K{k}"
            check(np.array_equal(z[:,k-1].argmax(1),archive[key]["pred"][0]),"Reference scores changed")
            values[f"{name}@{k}"] = z[:,k-1]
    reference = resources["T1C"]
    _,d = v3.load_cell("latent_token01","V3D",42,rows,shared,batches,reference)
    resources["V3D"] = d
    folder = ROOT/"latent_token01/V3D/s42"
    z = load_scores(folder/"dev.npz",rows,KS)
    values.update({f"V3D@{k}":z[:,k-1] for k in KS})
    with np.load(folder/"initial.npz",allow_pickle=False) as f:
        values["V3D.init"] = f["logits"]
    for arm in arms:
        x,resources[arm] = load_cell(run,arm,rows,shared,batches,reference,d["init"])
        values.update(x)
    for a,b in CONTROLS:
        if a in arms and b in arms:
            check(resources[a]["classifier_init"]==resources[b]["classifier_init"],"Classifier mismatch")
    return rows,values,resources


def render(s):
    lines = [f"# V4 主读出与辅助监督 · {s['run_id']}", "",
             f"种子 42，开发集 {s['n']} 题、{s['stems']} 个题干组。主指标只取各组按 K3 选轮后的主读出 K3。"
             "T1C 是独立短循环基线，V3D 使用八个可学习位置。B0 是独立单遍。所有预算从输入重新计算。","",
             "## 扩种判断","",
             "主头 K3 持平或下降时禁止扩种。净增 1–7 题只作复核，净增至少 8 题才优先考虑复验。"
             "辅助头、次预算和探针表现均不触发扩种。对照组只用于解释，结果不自动启动训练。","",
             "|组|K3 正确|相对 T1C 净增|差 pp|95% 区间|相对 V3D 净增|判断|",
             "|---|---:|---:|---:|---|---:|---|"]
    for a,d in s["gate"].items():
        p = s["pairs"][a+"@3−T1C@3"]
        lines.append(f"|{a}|{s['metrics'][a+'@3']['correct']}|{d['delta']:+d}|{p['delta_pp']:+.4f}|"
                     f"{p['ci95']}|{s['pairs'][a+'@3−V3D@3']['net']:+d}|{d['decision']}|")
    lines += ["","## 同权重各预算与读出","",
              "V41A/T 训练时仅对 K3 最后一次循环出口加 0.1 倍辅助交叉熵，主推理使用原答案位，"
              "aux 单独列出同一辅助分类器在各预算的读出。V42A/T 在后置层末将八行平均、归一化后用线性分类器。"
              "V42B/U 用末行接原 LM 头。A、B 使用隐式行，T、U 使用后缀前的普通文本行。"
              "init 表示保持主干与读出不变，恢复输入向量初值。ECE10 依最大概率分十个等宽箱。","",
              "|读出|正确|准确率 %|Top2 %|NLL|Brier|平均置信度 %|ECE10 %|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,m in s["metrics"].items():
        lines.append(f"|{name}|{m['correct']}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|{m['nll']:.6f}|"
                     f"{m['brier']:.6f}|{100*m['confidence']:.4f}|{100*m['ece10']:.4f}|")
    lines += ["","## 配对变化","",
              "从右侧切换到左侧。各预算、模型及联合差值按题干组同步有放回重抽 10,000 次，随机种子 62194。"
              "95% 百分位区间未涵盖训练随机性，未校正开发集选轮及多重比较。结果为开发集探索。","",
              "|比较|净增|差 pp|95% 区间|改对|改错|换答|错误 Jaccard|ΔNLL|ΔBrier|ΔECE10|",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,p in s["pairs"].items():
        j = p["error_jaccard"]
        lines.append(f"|{key}|{p['net']:+d}|{p['delta_pp']:+.4f}|{p['ci95']}|{p['fixed']}|{p['spoiled']}|"
                     f"{p['changed']}|{round(j,5) if j is not None else '—'}|{p['delta_nll']:+.6f}|"
                     f"{p['delta_brier']:+.6f}|{p['delta_ece10']:+.6f}|")
    if s["interactions"]:
        lines += ["","## 匹配对照的增益差","",
                  "隐式组相对 V3D 的增益减去文本组相对 T1C 的增益。匹配的是读出结构，"
                  "隐式组另有 8,192 个输入参数与额外序列长度。","",
                  "|对比|净差|差 pp|95% 区间|","|---|---:|---:|---|"]
        for key,p in s["interactions"].items():
            lines.append(f"|{key}|{p['net']:+d}|{p['delta_pp']:+.4f}|{p['ci95']}|")
    lines += ["","## 持续错误","",
              "持续错为 K1、K2、K3 全错。下表相对 T1C，脱离指至少一项预算改对，净减少为脱离减新增。"
              "单列 T1C 持续错而本组 K3 改对的题数。","",
              "|读出|全对|持续错|共同持续错|Jaccard|脱离|新增|K3 改对|净减少|减少 pp 的 95% 区间|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a,p in s["persistent"].items():
        j = p["jaccard"]
        lines.append(f"|{a}|{p['all_correct']}|{p['all_wrong']}|{p['shared']}|{round(j,5) if j is not None else '—'}|"
                     f"{p['escaped']}|{p['new_wrong']}|{p['fixed_at_k3']}|{p['net']:+d}|{p['ci95']}|")
    lines += ["","## 训练成本与选轮","",
              "三次候选依正确数、较低 NLL、较早轮次选优。成本覆盖全部更新。层 token 含右填充，"
              "前反向计算量估计为三倍前向加激活检查点重计算，前向包括投影及因果注意力矩阵乘。"
              "未计读出、归一化、逐元素操作和优化器。训练新增参数包含仅训练使用的辅助头。","",
              "|组|训练新增参数|各轮正确|选中轮|前向层 token|重算层 token|估计 PFLOP|卡|更新秒|峰值 GiB|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,r in s["resources"].items():
        c = r["costs"]
        flops = (3*c["forward_flops"]+c.get("recompute_flops",0))*1e-15
        lines.append(f"|{arm}|{r['new_params']}|{[x['dev']['correct'] for x in r['history']]}|{r['chosen']}|"
                     f"{c['layer_tokens']}|{c.get('recompute_layer_tokens',0)}|{flops:.5f}|{r['train_card']}|"
                     f"{r['train_seconds']:.3f}|{r['train_peak_gib']:.3f}|")
    lines += ["","## 优化与输入恢复","",
              "梯度为每步裁剪前的 L2 范数均值，分类器位移取末次更新相对初始参数的 L2。"
              "行梯度先跨步后跨行平均。输入恢复与相对位移使用选中权重，辅助 CE 未乘系数。","",
              "|组|全局梯度|分类权重梯度|偏置梯度|权重位移|辅助 CE|行梯度|行相对位移均值 %|恢复初值换答|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in s["arms"]:
        r = s["resources"][arm]
        c = r["costs"]
        def grad(key):
            return f"{c['classifier_grad'][key]['mean']:.6g}" if arm in CLASSIFIER else "—"
        w = f"{r['new_param_delta']['classifier.weight']:.6g}" if arm in CLASSIFIER else "—"
        ce = f"{c['aux_ce']:.6f}" if arm in AUX else "—"
        token = f"{np.mean(c['token_grad']['mean']):.6g}" if arm in LATENT else "—"
        delta = f"{100*np.mean(r['tokens']['relative_delta']):.5f}" if arm in LATENT else "—"
        reset = r["effect"]["changed_answers"] if arm in LATENT else "—"
        lines.append(f"|{arm}|{c['grad_mean']:.6g}|{grad('weight')}|{grad('bias')}|{w}|{ce}|{token}|{delta}|{reset}|")
    lines += ["","## 主读出推理成本","",
              "原始测时使用各自的评测卡和当时负载，跨卡差异仅供参考。辅助头单独回放，不计入主推理。","",
              "|读出|层 token|卡|秒|毫秒/题|峰值 GiB|","|---|---:|---:|---:|---:|---:|"]
    for arm,r in s["resources"].items():
        n = 8 if arm in (*LATENT,"V3D") else 0
        for k,tm in r["latency"].items():
            tokens = (328887+n*1562)*(28+4*(int(k)-1))
            lines.append(f"|{arm}@{k}|{tokens}|{r['eval_card']}|{tm['seconds']:.4f}|{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|")
    return "\n".join(lines)+"\n"


def build(run_id,arms,tag):
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",v) for v in (run_id,tag))
          and arms and len(set(arms))==len(arms) and set(arms)<=set(ARMS),"Bad report request")
    out = ROOT/run_id/"reports"/tag
    check(out.resolve()==out and not out.exists(),"Unsafe or existing report")
    rows,values,resources = load(run_id,arms)
    groups = np.array([r["stem_group"] for r in rows])
    ids = np.array([r["example_id"] for r in rows])
    y = np.array([r["answer"] for r in rows])
    check(len(y)==len(set(ids))==1562 and len(set(groups))==1546,"Wrong dev axis")
    stats,masks = analyze(values,y,groups,arms)
    check(stats["metrics"]["T1C@3"]["correct"]==1020 and stats["metrics"]["V3D@3"]["correct"]==1016,
          "Reference score mismatch")
    summary = dict(run_id=run_id,tag=tag,arms=arms,seed=42,split="dev",n=len(y),stems=len(set(groups)),
                   index_sha256=digest(INDEX),lock_sha256=old.LOCK_SHA,resources=resources,
                   bootstrap=dict(seed=62194,draws=10000,unit="stem_group"),
                   code_sha256={name:digest(HERE/name) for name in ("latent_util_report.py","latent_token_report.py",
                                "latent_probe.py","validation_report.py","compute_report.py","rank_audit.py","verify_decision.py")},
                   **stats)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp)/"draft"
        draft.mkdir()
        logits = np.stack(list(values.values()),axis=1)
        np.savez_compressed(draft/"predictions.npz",ids=ids,stem_group=groups,gold=y,names=np.array(list(values)),
                            logits=logits,pred=logits.argmax(2),persistent_names=np.array(list(masks)),
                            persistent=np.stack(list(masks.values()),axis=1))
        (draft/"report.md").write_text(render(summary),encoding="utf8")
        summary["files"] = {p.name:digest(p) for p in draft.iterdir()}
        ranks.write(draft/"summary.json",summary)
        check(not out.exists(),"Report collision")
        draft.rename(out)
    return out/"report.md"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_util_train01")
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--tag",required=True)
    print(build(**vars(p.parse_args())))
