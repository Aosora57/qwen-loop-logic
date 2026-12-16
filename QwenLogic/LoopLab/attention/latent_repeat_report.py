"""V42B paired dev replication, conditioned on the earlier seed-42 K3 screen."""
import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_util_report as audit
from latent_util_report import cost,v3,old,ranks,ROOT,REPO,HERE,INDEX,read,digest,match,check

SEEDS = (42,43,44)
NAMES = ("T1C","V42B")
SOURCE = "latent_util_train01"
FILES = ("config.json","train.json","eval_dev.json","best.pt","dev.npz","candidates.npz","initial.npz")
LOCKED = {"config.json":"3197a48232c68cb76b2dbd043e872f3c61030af493f75b8656aa66eb8a0ab6e6",
          "train.json":"d34d56a31616a6ea20b6a4f709e6c4c622d1428281d233c679c91d9b7eb77b6b",
          "eval_dev.json":"d0b2e9a256485fc0dad3133e99a71eb0d764f5e6ecca9d714fc653c87a575476"}


def check_init(init,seed):
    z = torch.randn((8,1024),generator=torch.Generator(device="cpu").manual_seed(seed),
                    device="cpu",dtype=torch.float32)*.029202167
    match(init,sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),dtype="float32")
    check(np.allclose(z.norm(dim=1).numpy(),init["row_norm"],rtol=1e-6,atol=0),"Initialization mismatch")


def dispatch(folder,run,seed,cfg,ev,hashes,screen):
    policy = REPO/"QwenLogic/RecurStudy"
    original = digest(HERE/"latent_util_dispatch.py")
    evidence = dict(run_id=run,arm="V42B",seed=seed,config_sha256=hashes["config.json"],
                    gpu_policy_sha256=digest(policy/"gpu_policy.py"),launcher_sha256=digest(policy/"run_on_card.py"))
    if seed==42:
        match(hashes,**LOCKED)
        evidence.update(wrapper_sha256=original)
    else:
        check(screen is not None and screen["net"]>0,"Missing positive seed-42 screen")
        evidence.update(wrapper_sha256=digest(HERE/"latent_util_repeat.py"),dispatch_sha256=original,
                        audit_sha256=digest(HERE/"latent_util_report.py"),screen=screen)
    records = {}
    previous = None
    for phase,obj,name in (("train",cfg,"train.json"),("eval",ev,"eval_dev.json")):
        p = folder/f"dispatch_{phase}.json"
        check(p.resolve()==p,"Symlinked dispatch")
        row = read(p)
        env = obj["environment"]
        audit.verify_card(env)
        card = env["physical_card"]
        check(card["physical_index"] in (4,5,6,7),"Invalid dispatch GPU")
        match(row,**evidence,phase=phase,card=card,artifact_sha256=hashes[name])
        start,stop = map(datetime.fromisoformat,(card["utc"],row["end_utc"]))
        check(start.tzinfo and stop.tzinfo and start<stop and (previous is None or previous<=start),"Dispatch order")
        previous = stop
        records[phase] = dict(record=row,sha256=digest(p))
    return records


def verify_trace(t,seed,batches):
    totals = v3.ledger(t,"V3D",batches,seed)
    match(t,**cost.aggregate(t["steps"]),checkpoint=True,train_tokens=2492412,micro_scale=1.,
          recompute_layer_tokens=totals["layer_tokens"],recompute_flops=totals["forward_flops"],
          total_seconds=round(sum(h["seconds"] for h in t["history"]),4),peak_gib=max(h["peak"] for h in t["history"]))
    match(t["master"],tensor_count=311,copy="per_tensor",token_index=0)
    for s in t["steps"]:
        match(s,partition_k=0,aux_ce=0.,classifier_grad={},classifier_update={},
              recompute_layer_tokens=s["layer_tokens"],recompute_flops=s["forward_flops"])
        check(0<=s["grad_norm"]<np.inf,"Invalid global gradient")
    for i,h in enumerate(t["history"]):
        match(h,epoch=i+1,start_step=i*267+1,**cost.aggregate(t["steps"][i*267:i*267+267]))
        check(0<h["peak"]<np.inf and 0<h["seconds"]<np.inf,"Missing training timing")
    totals.update(recompute_layer_tokens=t["recompute_layer_tokens"],recompute_flops=t["recompute_flops"])
    return totals


def load_candidate(run,seed,rows,shared,batches,baseline,template=None,screen=None):
    folder = ROOT/run/"V42B"/f"s{seed}"
    check(all((folder/f).resolve()==folder/f for f in FILES),"Unsafe artifact path")
    cfg,t,ev = (read(folder/f) for f in FILES[:3])
    hashes = {f:digest(folder/f) for f in FILES}
    records = dispatch(folder,run,seed,cfg,ev,hashes,screen)
    check_init(cfg["initialization"],seed)
    for obj in (cfg,t,ev):
        match(obj,run_id=run,seed=seed,arm="V42B",deterministic=True,checkpoint=True,
              params=596058112,new_params=8192,initialization=cfg["initialization"])
    if seed==42:
        audit.verify_protocol(run,"V42B",cfg,t,ev,shared,baseline,cfg["initialization"],hashes)
    else:
        # Training seed, I1 draw and physical dispatch are the only allowed differences.
        expected = dict(template,run_id=run,seed=seed,environment=cfg["environment"],
                        initialization=cfg["initialization"])
        check(cfg==expected,"V42B training protocol drift")
    for obj in (cfg,ev):
        match(obj,budgets=[1,2,3],source_sha256=cfg["source_sha256"],model_sha256=cfg["model_sha256"],
              precision=cfg["precision"],head="letter")
        check(ranks.report._environment(obj["environment"])==shared["protocol"]["environment"],"Runtime changed")
    for obj in (t,ev):
        match(obj,config_sha256=hashes["config.json"],checkpoint_sha256=hashes["best.pt"],
              candidates_sha256=hashes["candidates.npz"])
    match(ev,split="dev",n=len(rows),exact_selected=True,dev_sha256=hashes["dev.npz"],
          train_sha256=hashes["train.json"],initial_sha256=hashes["initial.npz"],eval_index_sha256=digest(INDEX),
          validation=dict(ids_match=True,gold_match=True,finite=True,budget_order=[1,2,3]),
          tokens=t["history"][t["chosen"]-1]["tokens"],classifier_sha256={},
          padded_tokens=328887+8*1562,valid_tokens=323547+8*1562,
          layer_tokens={str(k):(328887+8*1562)*(28+4*(k-1)) for k in audit.KS})
    check(set(ev["latency"])=={"1","2","3"},"Timing budgets mismatch")
    for timing in ev["latency"].values():
        cost.require_timing(timing,len(rows))
    match(ev,peak_gib=max(x["peak_gib"] for x in ev["latency"].values()))
    totals = verify_trace(t,seed,batches)
    z = audit.load_scores(folder/"dev.npz",rows,audit.KS)
    audit.verify_candidates(t,folder/"candidates.npz",rows,z[:,2])
    y = np.array([r["answer"] for r in rows])
    with np.load(folder/"initial.npz",allow_pickle=False) as f:
        iz = f["logits"]
        check(np.array_equal(f["ids"],[r["example_id"] for r in rows]) and np.array_equal(f["gold"],y)
              and iz.shape==z[:,2].shape and int(f["budget"])==3,"Initial readout misalignment")
    effect = ev["initial_effect"]
    match(effect,k=3,n=len(y),repeat_max_abs_diff=0.,changed_answers=int((iz.argmax(1)!=z[:,2].argmax(1)).sum()))
    audit.verify_score(effect["initial"],iz,y)
    audit.verify_score(effect["normal"],z[:,2],y)
    rec = dict(seed=seed,run_id=run,arm="V42B",chosen=t["chosen"],history=t["history"],sha256=hashes,
               dispatch=records,costs=totals,train_card=records["train"]["record"]["card"]["physical_index"],
               eval_card=records["eval"]["record"]["card"]["physical_index"],train_seconds=t["total_seconds"],
               train_peak_gib=t["peak_gib"],latency=ev["latency"],initialization=cfg["initialization"])
    return z,rec,cfg


def load(run,seeds=SEEDS):
    rows,original,prior,shared = old.load("u001",seeds)
    y = np.array([r["answer"] for r in rows])
    check(len(rows)==1562 and len({r["stem_group"] for r in rows})==1546,"Unexpected dev index")
    batches = cost.batches()
    resources = {name:[] for name in NAMES}
    scores,screen,template = [],None,None
    for i,seed in enumerate(seeds):
        ref = prior["T1C"][i]
        match(ref,run_id="t101",arm="T1C",seed=seed)
        ref["costs"] = cost.aggregate(list(cost.expected("U1E",batches,seed)))
        match(ref,layer_tokens=ref["costs"]["layer_tokens"])
        dev = ROOT/"t101/T1C"/f"s{seed}"/"dev.npz"
        check(digest(dev)==ref["sha256"]["dev.npz"],"T1C archive changed")
        baseline = audit.load_scores(dev,rows,audit.KS)
        for j,k in enumerate(audit.KS):
            check(np.array_equal(baseline[:,j].argmax(1),original[f"K{k}"]["pred"][i]),"T1C prediction mismatch")
        z,rec,cfg = load_candidate(SOURCE if seed==42 else run,seed,rows,shared,batches,ref,template,screen)
        if seed==42:
            template = cfg
            sources = {name:dict(run_id=r["run_id"],sha256=r["sha256"],chosen=r["chosen"],
                                 correct=int((v[:,2].argmax(1)==y).sum()))
                       for name,r,v in zip(NAMES,(ref,rec),(baseline,z),strict=True)}
            net = sources["V42B"]["correct"]-sources["T1C"]["correct"]
            check(net>0 and sources["T1C"]["correct"]==1020,"Screen mismatch")
            screen = dict(seed=42,split="dev",k=3,n=len(rows),net=net,sources=sources,index_sha256=digest(INDEX))
        scores.append(np.stack((baseline,z)))
        resources["T1C"].append(ref)
        resources["V42B"].append(rec)
    return rows,np.stack(scores),resources,screen


def verified(seed,run="latent_repeat01"):
    """Audit one completed arm against the original screen. Does not require the other new seed."""
    check(seed in SEEDS and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",run),"Invalid seed or run")
    _,z,resources,_ = load(run,(42,) if seed==42 else (42,seed))
    rec = resources["V42B"][-1]
    path = ROOT/rec["run_id"]/"V42B"/f"s{seed}"/"config.json"
    check(digest(path)==rec["sha256"]["config.json"],"Configuration changed")
    return read(path),rec,z[-1,1]


def analyze(z,gold,groups):
    check(z.shape==(3,2,len(gold),3,4) and len(gold)==len(groups) and np.isfinite(z).all(),
          "Expected three complete paired seeds")
    scores = {}
    for j,arm in enumerate(NAMES):
        for k in audit.KS:
            scores[arm,k] = ranks.stack([ranks.rank_scores(x,gold) for x in z[:,j,:,k-1]])
    cohorts,requests = {},[]
    for label,idx in (("42",[0]),("43",[1]),("44",[2]),("43–44",[1,2]),("42–44",[0,1,2])):
        sel = {key:{field:arr[idx] for field,arr in s.items()} for key,s in scores.items()}
        metrics,pairs = {},{}
        for k in audit.KS:
            a,b = (sel[name,k] for name in NAMES)
            for arm,s in zip(NAMES,(a,b),strict=True):
                hit = s["rank"]==1
                metrics[f"{arm}@{k}"] = dict(ranks.metrics(s),correct=int(hit.sum()),each=hit.sum(1).tolist())
            diff = (b["rank"]==1).astype(int)-(a["rank"]==1)
            pair = ranks.transitions(a,b)
            pair.update(net=int(diff.sum()),each=diff.sum(1).tolist(),
                        jaccard=audit.overlap(a["rank"]!=1,b["rank"]!=1),
                        delta_ece10=metrics[f"V42B@{k}"]["ece10"]-metrics[f"T1C@{k}"]["ece10"])
            check(pair["net"]==pair["fixed"]-pair["spoiled"],"Inconsistent K pairing")
            pairs[str(k)] = pair
            requests.append((pair,diff.mean(0)))
        a,b = (np.logical_and.reduce([sel[name,k]["rank"]!=1 for k in audit.KS]) for name in NAMES)
        diff = a.astype(int)-b
        persistent = dict(T1C=int(a.sum()),V42B=int(b.sum()),shared=int((a&b).sum()),jaccard=audit.overlap(a,b),
                          escaped=int((a&~b).sum()),new=int((~a&b).sum()),net=int(diff.sum()),
                          fixed_k3=int((a&(sel["V42B",3]["rank"]==1)).sum()),delta_pp=float(100*diff.mean()))
        requests.append((persistent,diff.mean(0)))
        cohorts[label] = dict(seeds=[SEEDS[i] for i in idx],metrics=metrics,pairs=pairs,persistent=persistent)
    # Seed means enter a single cluster bootstrap. Every resampled stem retains all of its rows.
    for (obj,_),ci in zip(requests,audit.intervals([d for _,d in requests],groups),strict=True):
        obj["ci95"] = ci
    return cohorts


def fmt(x):
    return "—" if x is None else f"{x:.5f}"


def render(s):
    cohorts = s["cohorts"]
    lines = ["# V42B 对 T1C · 三种子开发集复验","",
             "固定主比较为各自选中权重的 K3。种子 42 来自 latent_util_train01，初筛净增 1 题后补跑 43 和 44。"
             f"补跑来自 {s['run_id']}，三份 T1C 对照均来自 t101 的同种子权重。每种子 1,562 题、1,546 个题干组。"
             "先单列新增两种子，再列含初筛的三种子。K1 和 K2 仅作诊断。",""]
    for name in ("43–44","42–44"):
        p = cohorts[name]["pairs"]["3"]
        lo,hi = p["ci95"]
        note = ("区间包含零，无法确认提升。" if lo<=0<=hi else
                "区间完全低于零，方向为下降。" if hi<0 else "区间完全高于零，支持本批题上的正向差异。")
        lines += [f"**种子 {name}** 的 K3 改对 {p['fixed']} 题次、改错 {p['spoiled']} 题次，"
                  f"净增 {p['net']:+d} 题次，平均差 {p['delta_pp']:+.4f} 个百分点，95% 区间 [{lo:+.4f}, {hi:+.4f}]。{note}",""]
    lines += ["先在同题内对种子差值平均，再按题干组同步有放回抽样 10,000 次，随机种子 62194。"
              "题数按种子和题目组成的题次合计，错误集合也按题次配对。未挑选种子或改用表现最佳的预算。"
              "既往在同一开发集筛选和选轮，区间未校正多重比较，也不包括全部训练随机性。","",
              "## 同预算配对变化","","从 T1C 切换到 V42B。","",
              "|种子|预算|T1C 正确|V42B 正确|净增|差 pp|95% 区间|改对|改错|换答|错误 Jaccard|",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        for k in ("3","1","2"):
            p = c["pairs"][k]
            a,b = [c["metrics"][arm+"@"+k] for arm in NAMES]
            lines.append(f"|{name}|K{k}|{a['correct']}|{b['correct']}|{p['net']:+d}|{p['delta_pp']:+.4f}|{p['ci95']}|"
                         f"{p['fixed']}|{p['spoiled']}|{p['changed']}|{fmt(p['jaccard'])}|")
    lines += ["","## 分类与校准","","ECE10 按最大概率分十个等宽箱，合并种子时汇总全部题次。","",
              "|种子|模型与预算|正确/题次|准确率 %|Top2 %|NLL|Brier|平均置信度 %|ECE10 %|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        for key,m in c["metrics"].items():
            lines.append(f"|{name}|{key}|{m['correct']}/{m['n']}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|"
                         f"{m['nll']:.6f}|{m['brier']:.6f}|{100*m['confidence']:.4f}|{100*m['ece10']:.4f}|")
    lines += ["","## 三预算持续错","","同一权重的三个预算均答错才计入。脱离指至少一个预算改对，另列其中 K3 改对数。"
              "净减少按 T1C 减 V42B 计算。","",
              "|种子|T1C|V42B|交集|Jaccard|脱离|K3 改对|新增|净减少|减少 pp 的 95% 区间|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name,c in cohorts.items():
        p = c["persistent"]
        lines.append(f"|{name}|{p['T1C']}|{p['V42B']}|{p['shared']}|{fmt(p['jaccard'])}|{p['escaped']}|"
                     f"{p['fixed_k3']}|{p['new']}|{p['net']:+d}|{p['ci95']}|")
    lines += ["","## 选轮和训练成本","",
              "两组均以 K1、K3 联合训练 801 步，按 K3 正确数、较低 NLL、较早轮次选优。"
              "V42B 另有 8,192 个输入参数，末个隐式行经原归一化和 LM 头读出。"
              "层 token 含右填充。估算前反向 PFLOP 为三倍前向矩阵计算加激活检查点重算，"
              "仅计投影与因果注意力，未计优化器、归一化、读出和验证。","",
              "|种子|模型|各轮 K3 正确|选中轮|前向层 token|重算层 token|估计 PFLOP|训练卡|更新秒|峰值 GiB|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    recs = [s["resources"][a][i] for i in range(3) for a in NAMES]
    for r in recs:
        c = r["costs"]
        flops = (3*c["forward_flops"]+c.get("recompute_flops",0))*1e-15
        hits = [h["dev"]["correct"] for h in r["history"]]
        lines.append(f"|{r['seed']}|{r['arm']}|{hits}|{r['chosen']}|{c['layer_tokens']}|{c.get('recompute_layer_tokens',0)}|"
                     f"{flops:.5f}|{r['train_card']}|{r['train_seconds']:.3f}|{r['train_peak_gib']:.3f}|")
    lines += ["","## 推理计时","","原始 36 批，独立预算，跨卡和不同时段仅作参考。","",
              "|种子|模型|预算|评测卡|层 token|秒|毫秒/题|峰值 GiB|","|---|---|---|---:|---:|---:|---:|---:|"]
    for r in recs:
        for k in audit.KS:
            tm = r["latency"][str(k)]
            layer = (328887+int(r["arm"]=="V42B")*8*1562)*(28+4*(k-1))
            lines.append(f"|{r['seed']}|{r['arm']}|K{k}|{r['eval_card']}|{layer}|{tm['seconds']:.4f}|"
                         f"{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|")
    return "\n".join(lines)+"\n"


def build(run_id):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",run_id) and run_id not in (SOURCE,"t101","reference"),
          "Invalid run ID")
    out = ROOT/run_id/"reports/paired"
    check(out.resolve()==out and not out.exists(),"Unsafe or existing report")
    for seed in SEEDS[1:]:
        check((ROOT/run_id/"V42B"/f"s{seed}/dispatch_eval.json").is_file(),f"Missing evaluation {seed}")
    rows,z,resources,screen = load(run_id)
    y = np.array([r["answer"] for r in rows])
    groups = np.array([r["stem_group"] for r in rows])
    s = dict(run_id=run_id,split="dev",primary="V42B@3−T1C@3",seeds=list(SEEDS),new=[43,44],screen=screen,
             resources=resources,lock_sha256=old.LOCK_SHA,index_sha256=digest(INDEX),
             bootstrap=dict(unit="stem_group",draws=10000,seed=62194),cohorts=analyze(z,y,groups),
             code_sha256={f:digest(HERE/f) for f in ("latent_repeat_report.py","latent_util_report.py",
                          "latent_probe.py","latent_token_report.py","validation_report.py","compute_report.py",
                          "verify_decision.py","rank_audit.py")})
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp)/"draft"
        draft.mkdir()
        (draft/"report.md").write_text(render(s),encoding="utf8")
        np.savez_compressed(draft/"predictions.npz",ids=[r["example_id"] for r in rows],gold=y,stem_group=groups,
                            seeds=SEEDS,arms=NAMES,budgets=audit.KS,logits=z,pred=z.argmax(4))
        s["files"] = {p.name:digest(p) for p in draft.iterdir()}
        ranks.write(draft/"summary.json",s)
        check(not out.exists(),"Report collision")
        draft.rename(out)
    return out/"report.md"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_repeat01")
    print(build(**vars(p.parse_args())))
