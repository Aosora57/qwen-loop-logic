"""U2-B, U3 and U4. Frozen independent T1C dev forwards from the original inputs.

Use ../RecurStudy/run_on_card.py INDEX attention/loop_replay.py --suite budgets
--run-id RUN --source-run t101 --seed 42. Give each suite a fresh run ID.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import random
import re
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from attention import short_joint as joint, first_pass_replay as fp
import short_joint_report as audit
import rank_audit as rank
from permutation import dev_rows
from rank_audit import report, read, require, sha, write
import extract
import gpu_policy

dt = joint.dt
START, STOP = 6, 10
ROLES = ("stem","question","options","decision")
SUITES = ("budgets","interventions","split")
ROLE_DEFINITION = {
    "stem":"Token overlaps stripped stem text, excluding instruction and chat template",
    "question":"Token overlaps stripped question text, excluding preceding newline",
    "options":"Token overlaps any displayed option including its letter, dot and space",
    "decision":"Final non-padding token only, not the whole assistant suffix",
}


def char_roles(row, bounds, offsets):
    """1-based role codes. 0 denotes everything else, including padding."""
    spans = [(bounds[0]-len(row["text"].strip()),bounds[0],1),
             (bounds[1]-len(row["question"].strip()),bounds[1],2)]
    spans += [(bounds[i-1]+1,bounds[i],3) for i in range(2,6)]
    result = np.zeros(len(offsets),np.int8)
    for i,(left,right) in enumerate(offsets):
        matches = {role for start,end,role in spans if max(start,left)<min(end,right)}
        require(len(matches)<=1,"Token spans two roles")
        if matches:
            result[i] = matches.pop()
    require(result[-1]==0,"Decision overlaps a text span")
    result[-1] = 4
    return result


def role_batches(rows, tok, batches):
    pairs = [extract.prompt(r,tok,(0,1,2,3)) for r in rows]
    enc = tok([s for s,_ in pairs],add_special_tokens=False,return_offsets_mapping=True,
              padding=False,truncation=False)
    roles = [char_roles(row,bounds,off) for row,(_,bounds),off in
             zip(rows,pairs,enc["offset_mapping"],strict=True)]
    buckets = []
    for x,pos,ix in batches:
        out = np.zeros(tuple(x.shape),np.int8)
        for j,(i,end,tokens) in enumerate(zip(ix.tolist(),pos[:,-1].tolist(),x.tolist(),strict=True)):
            require(len(roles[i])==end+1 and tokens[:end+1]==enc["input_ids"][i],
                    "Token role alignment mismatch")
            out[j,:end+1] = roles[i]
        buckets.append(torch.as_tensor(out,device=x.device))
    counts = np.array([np.bincount(r,minlength=5)[1:] for r in roles])
    return buckets,counts


def cost_basis(cfg, shapes):
    """One MAC per multiply-add. Count padded projections, causal QK+AV and four final logits."""
    d, f = cfg.hidden_size, cfg.intermediate_size
    q, kv = cfg.num_attention_heads*cfg.head_dim, cfg.num_key_value_heads*cfg.head_dim
    tokens = sum(n*l for n,l in shapes)
    pairs = sum(n*l*(l+1)//2 for n,l in shapes)
    return dict(padded_tokens=tokens,causal_pairs=pairs,hidden_size=d,intermediate_size=f,
                q_width=q,kv_width=kv,attn_macs=2*d*(q+kv)*tokens + 2*q*pairs,
                ffn_macs=3*d*f*tokens,readout_macs=4*d*sum(n for n,_ in shapes))


def plan(suite, basis):
    require(suite in SUITES,"Unexpected suite")
    variants = {f"K{k}":dict(k=k) for k in range(1,7 if suite=="budgets" else 4)}
    if suite=="interventions":
        variants.update(skip2=dict(k=3,skip=2),skip3=dict(k=3,skip=3),
                        alpha25=dict(k=3,alpha=.25),alpha40=dict(k=3,alpha=.4))
        variants.update({f"drop{i}":dict(k=3,drop=i) for i in range(START,STOP)})
        variants.update({role:dict(k=3,role=role) for role in ROLES})
    if suite=="split":
        # Match the extra work of two full four-layer passes, not their layer count.
        target = 2*(basis["attn_macs"]+basis["ffn_macs"])
        for branch in ("attn","ffn"):
            nearest = 1+int(target/basis[branch+"_macs"]+.5)
            for k in (1,3,nearest):
                variants[f"{branch}{k}"] = dict(k=k,branch=branch)
    return variants


class Replay(joint.ShortJoint):
    def __init__(self,lm):
        super().__init__(lm,"T1C")

    def partial_block(self,h,pe,pos,branch):
        require(branch in ("attn","ffn"),"Bad split branch")
        for i in range(START,STOP):
            layer = self.base.model.layers[i]
            if branch=="attn":
                delta,_ = layer.self_attn(hidden_states=layer.input_layernorm(h),attention_mask=None,
                                          position_ids=pos,position_embeddings=pe,use_cache=False)
            else:
                delta = layer.mlp(layer.post_attention_layernorm(h))
            h = h + delta
        return h

    def forward(self,x,positions,spec,roles=None):
        h,pe,pos = self.prefix(x)
        k = spec["k"]
        mask = None
        if "role" in spec:
            require(roles is not None and roles.shape==x.shape,"Missing role mask")
            mask = (roles==ROLES.index(spec["role"])+1).unsqueeze(-1)
        for step in range(1,k+1):
            if step==spec.get("skip"):
                continue
            if step>1 and "branch" in spec:
                q = self.partial_block(h,pe,pos,spec["branch"])
            elif step>1 and "drop" in spec:
                layer = spec["drop"]
                q = self.segment(h,START,layer,pe,pos)
                q = self.segment(q,layer+1,STOP,pe,pos)
            else:
                q = self.segment(h,START,STOP,pe,pos)
            update = q if k==1 else torch.lerp(h.float(),q.float(),spec.get("alpha",1./k)).to(q.dtype)
            h = torch.where(mask,update,h) if step>1 and mask is not None else update
        return self.decode(h,positions[:,-1],pe,pos),h


def count_calls(net, batch, spec, roles):
    """Measure one warm-up forward without including hooks in latency."""
    calls = Counter()
    def hook(key):
        def count(*_):
            calls[key] += 1
        return count
    with ExitStack() as stack:
        for i,layer in enumerate(net.base.model.layers):
            for name,module in (("attn",layer.self_attn),("ffn",layer.mlp)):
                stack.enter_context(module.register_forward_hook(hook((name,i))))
        net(*batch[:2],spec,roles)
    counts = {name:[calls[name,i] for i in range(28)] for name in ("attn","ffn")}
    for name,visits in counts.items():
        for i,n in enumerate(visits):
            repeat = START<=i<STOP and spec.get("drop")!=i and spec.get("branch",name)==name
            require(n==(spec["k"]-int("skip" in spec) if repeat else 1),f"Unexpected {name} calls at {i}")
    return counts


def costs(visits,basis,valid):
    a,f = [sum(visits[name]) for name in ("attn","ffn")]
    macs = a*basis["attn_macs"]+f*basis["ffn_macs"]+basis["readout_macs"]
    baseline = 36*(basis["attn_macs"]+basis["ffn_macs"])+basis["readout_macs"]
    return dict(attn_calls=a,ffn_calls=f,visits=visits,macs=macs,mac_ratio_vs_k3=macs/baseline,
                attn_tokens=a*basis["padded_tokens"],ffn_tokens=f*basis["padded_tokens"],
                valid_attn_tokens=a*valid,valid_ffn_tokens=f*valid)


def source(run,seed,rows):
    """Load the matched S4J protocol first, then check all T1C input/weight hashes."""
    shared = {}
    _,control = audit.tr.load(rank.ROOT/"transfer01","S4J",seed,rows,shared)
    _,ref = audit.load_short(rank.ROOT/run,"T1C",seed,rows,shared,control)
    folder = dt.tr.run_dir(run,"T1C",seed)
    with np.load(folder/"dev.npz",allow_pickle=False) as f:
        original = f["logits"]
    return folder,ref,original


def verify_logits(logits, variants, original):
    require(logits.shape==(len(variants),len(original),4) and logits.dtype==np.float32
            and np.isfinite(logits).all(),"Invalid logits")
    for j,(name,spec) in enumerate(variants.items()):
        if name in ("K1","K2","K3") or spec["k"]==1:
            require(np.array_equal(logits[j],original[:,spec["k"]-1]),f"Mismatch at {name}")


@torch.no_grad()
def replay(net,ds,buckets,suite,original):
    batches,y,nt = ds
    device = y.device
    shapes = [list(x.shape) for x,_,_ in batches]
    basis = cost_basis(net.base.config,shapes)
    variants = plan(suite,basis)
    n,m = len(y),len(variants)
    require(np.array_equal(np.sort(np.concatenate([ix.cpu().numpy() for _,_,ix in batches])),np.arange(n)),
            "Invalid row permutation")
    logits = np.empty((m,n,4),np.float32)
    hidden = np.empty((m,n,len(fp.FIELDS)),np.float32)
    times = np.zeros((m,len(batches)),float)
    peaks = np.zeros(m)
    net.eval()
    with dt.autocast_ctx(device):
        calls = [count_calls(net,batches[0],spec,buckets[0]) for spec in variants.values()]
    for b,((x,pos,ix),codes) in enumerate(zip(batches,buckets,strict=True)):
        idx = ix.cpu().numpy()
        for j,(name,spec) in enumerate(variants.items()):
            dt.sync(device,reset=True)
            start = time.perf_counter()
            with dt.autocast_ctx(device):
                z,h = net(x,pos,spec,codes)
            dt.sync(device)
            times[j,b] = time.perf_counter()-start
            peaks[j] = max(peaks[j],dt.peak(device))
            logits[j,idx] = z.float().cpu().numpy()
            if j==0:
                baseline = h.cpu()
            hidden[j,idx] = fp.drift(h,baseline.to(device),pos[:,-1]).cpu().numpy()
            del z,h
        if b==0 or (b+1)%6==0:
            print(suite,b+1,"/",len(batches),"forward seconds",round(times.sum(),2),flush=True)
    verify_logits(logits,variants,original)
    require(np.isfinite(hidden).all() and not hidden[0,:,1].any(),"Invalid drift")
    results = {}
    for j,(name,spec) in enumerate(variants.items()):
        seconds = float(times[j].sum())
        results[name] = dict(plan=spec,metrics=rank.metrics(rank.rank_scores(logits[j],y.cpu().numpy())),
              hidden=dict(zip(fp.FIELDS,hidden[j].mean(0,dtype=np.float64).tolist())),seconds=seconds,
              ms_per_sample=1000*seconds/n,peak_gib=float(peaks[j]),batch_count=len(batches),
              **costs(calls[j],basis,nt))
    return dict(logits=logits,archive_logits=original,names=np.array(list(variants)),hidden=hidden,
                fields=np.array(fp.FIELDS),batch_seconds=times,batch_shapes=np.array(shapes)),results,basis


def code_hashes():
    return {name:sha(HERE/name) for name in ("loop_replay.py","first_pass_replay.py","short_joint.py",
                                            "rank_audit.py","short_joint_report.py")}


def setup(seed):
    require(getattr(gpu_policy.select,"active",False),"Use run_on_card.py")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES")
    require(uuid in (audit.GPU3,audit.GPU4),"Only physical GPU 3 or 4 is authorized")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    random.seed(seed)
    device = dt.select_device(False)
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one GPU")
    return device


def run(args):
    out = dt.tr.run_dir(args.run_id,"T1C",args.seed)
    require(out.resolve()==out and not out.exists(),"Existing or unsafe output")
    device = setup(args.seed)
    rows = dev_rows()
    index = dt.check_dev(rows)
    folder,ref,original = source(args.source_run,args.seed,index)
    info = joint.transfer.provenance(device,joint.ARMS["T1C"])
    path = HERE/"short_joint.py"
    info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = sha(path)
    dt._check_provenance(read(folder/"config.json"),info)
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = dt.reload_model(Replay(lm).to(device),folder/"best.pt").requires_grad_(False)
    ds = dt.make_batches(rows,tok,device)
    buckets,counts = role_batches(rows,tok,ds[0])
    arrays,results,basis = replay(net,ds,buckets,args.suite,original)
    arrays.update(ids=np.array([r["example_id"] for r in index]),gold=ds[1].cpu().numpy(),
                  groups=np.array([r["stem_group"] for r in index]),roles=np.array(ROLES),role_counts=counts)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    meta = dict(run_id=args.run_id,source_run=args.source_run,suite=args.suite,arm="T1C",seed=args.seed,
                split="dev",n=len(index),stems=len(set(arrays["groups"])),params=ref["params"],training_updates=0,
                source=ref,provenance=info,code_sha256=code_hashes(),index_sha256=sha(report.INDEX),
                scores_sha256=sha(out/"scores.npz"),exact_k123=True,valid_tokens=ds[2],role_definition=ROLE_DEFINITION,
                warmup_batches=1,basis=basis,results=results)
    write(out/"summary.json",meta)
    print(out,"verified independent K1/K2/K3",flush=True)


def load(run,source_run,seed,suite,index):
    folder = dt.tr.run_dir(run,"T1C",seed)
    meta = read(folder/"summary.json")
    base,ref,original = source(source_run,seed,index)
    report._expect(meta,run_id=run,source_run=source_run,seed=seed,arm="T1C",suite=suite,split="dev",n=len(index),
                   source=ref,params=596049920,training_updates=0,exact_k123=True,code_sha256=code_hashes(),
                   scores_sha256=sha(folder/"scores.npz"),index_sha256=sha(report.INDEX),warmup_batches=1,
                   valid_tokens=323547,role_definition=ROLE_DEFINITION)
    dt._check_provenance(read(base/"config.json"),meta["provenance"])
    uuid = audit.card(meta["provenance"]["environment"])
    require(uuid in (audit.GPU3,audit.GPU4),"Unexpected replay device")
    with np.load(folder/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for name,key in (("ids","example_id"),("gold","answer"),("groups","stem_group")):
        require(np.array_equal(data[name],[r[key] for r in index]),"Bad "+name)
    shapes = data["batch_shapes"].tolist()
    require(len(shapes)==36 and sum(n for n,_ in shapes)==len(index),"Batch shape mismatch")
    basis = cost_basis(argparse.Namespace(**read(dt.tr.MODEL_DIR/"config.json")),shapes)
    variants = plan(suite,basis)
    require(basis==meta["basis"] and basis["padded_tokens"]==328887 and data["names"].tolist()==list(variants)
            and data["fields"].tolist()==list(fp.FIELDS) and np.array_equal(data["archive_logits"],original)
            and data["roles"].tolist()==list(ROLES) and (data["role_counts"][:,-1]==1).all(),"Axes differ")
    verify_logits(data["logits"],variants,original)
    scores = {}
    for j,(name,spec) in enumerate(variants.items()):
        r = meta["results"][name]
        scores[name] = rank.rank_scores(data["logits"][j],data["gold"])
        times = data["batch_seconds"][j]
        require((times>0).all() and r["peak_gib"]>0,"Invalid timing")
        report._expect(r,plan=spec,metrics=rank.metrics(scores[name]),batch_count=len(times),seconds=float(times.sum()),
                       ms_per_sample=1000*float(times.sum())/len(index),
                       hidden=dict(zip(fp.FIELDS,data["hidden"][j].mean(0,dtype=np.float64).tolist())),
                       **costs(r["visits"],basis,meta["valid_tokens"]))
    return scores,meta["results"],audit.CARDS[uuid]


def summarize(cells,seeds,groups,suite):
    scores = {k:rank.stack([s[k] for s,_,_ in cells]) for k in cells[0][0]}
    summary = dict(metrics={}, paired={}, hardware=[],suite=suite,seeds=seeds)
    lines = [f"# T1C 冻结回放 · {suite}", "",
        f"开发集 {len(groups)} 题，种子 {seeds}。每个方案从输入独立计算。K1、K2、K3 与对应重载分数逐值相同。"
        "K1 与 K3 有训练监督，K2 是插值，K4–6 属于外推。以下为探索性开发集分析。",
        "", "|方案|逐种子正确数|准确率%|平均正解名次|NLL|Brier|置信度|ECE10|窗口相对漂移|决策位相对漂移|",
        "|---|---|---|---|---|---|---|---|---|---|"]
    for name,s in scores.items():
        m = rank.metrics(s)
        m["correct"] = (s["rank"]==1).sum(1).tolist()
        m["hidden"] = {key:float(np.mean([r[name]["hidden"][key] for _,r,_ in cells])) for key in fp.FIELDS}
        summary["metrics"][name] = m
        lines.append(f"|{name}|{m['correct']}|{100*m['top1']:.4f}|{m['mean_rank']:.5f}|{m['nll']:.6f}|"
                     f"{m['brier']:.6f}|{m['confidence']:.6f}|{m['ece10']:.6f}|"
                     f"{m['hidden']['relative_drift']:.6f}|{m['hidden']['decision_relative_drift']:.6f}|")
    lines += ["", "窗口漂移以 K1 首次完整 G 输出为参照，排除填充后按题计算相对范数再平均。"
              "按题对种子差求均值，以题干组为单位配对重采样 10,000 次（62194）。"
              "区间不含训练随机性，未校正多次比较。改对错和换答按题次合计。",
              "", "|差值|逐种子差pp|均差pp|95%区间|改对|改错|换答|ΔNLL|ΔBrier|","|---|---|---|---|---|---|---|---|---|"]
    pairs = [(a,"K3") for a in scores if a!="K3"] + [("K3","K1"),("K2","K1")]
    if suite=="interventions":
        pairs.extend([("skip2","K2"),("skip3","K2")])
        lines.insert(3,"skip2/3 直接省略该次更新，其他轮分母仍为 3。alpha25/40 每轮均取 0.25/0.40。"
             "drop6–9 在第 2、3 轮绕过相应层。角色干预在额外轮仍运行完整块，仅将整块更新写回指定位置。"
             "题干、问题按去空白内容字符区间取有交集的 token，剔除模板和独立换行。选项含 A–D 字母及标点，"
             "决策位仅最后一个有效 token。敏感性不能直接证明逻辑分工。\n")
    if suite=="split":
        pairs.append(("attn3","ffn3"))
        lines.insert(3,"首轮完整运行四层 G，额外轮顺序执行四层的注意力残差或 FFN 残差。"
             "每轮都对整个窗口应用 1/K 阻尼。分别列相同步数和最接近 K3 估算算量的整数步数。\n")
    for a,b in pairs:
        p = rank.paired(scores[b],scores[a],groups)
        summary["paired"][a+"-"+b] = p
        boot = p["bootstrap"]
        lines.append(f"|{a} − {b}|{boot['each']}|{boot['pp']:+.4f}|{boot['ci95']}|{p['fixed']}|"
                     f"{p['spoiled']}|{p['changed']}|{p['delta_nll']:+.6f}|{p['delta_brier']:+.6f}|")
    lines += ["", "## 成本与调用", "",
              "每种子每方案预热首批，计时含独立前向、不含统计与拷贝。仅在同卡比较，峰值为框架分配显存。"
              "单次前向的注意力和 FFN 调用含窗口外层。算量为全开发集，计填充、Q/K/V/O、因果三角 QK 和 AV、"
              "三次 FFN 投影和末位四行读出，不计归一化与逐元素运算。一个 MAC 约等于两个 FLOP。",
              "", "|种子|物理卡|方案|注意力/FFN|TMAC|相对K3|秒|毫秒/题|峰值GiB|","|---|---|---|---|---|---|---|---|---|"]
    for seed,(_,results,card) in zip(seeds,cells,strict=True):
        summary["hardware"].append(dict(seed=seed,card=card,results=results))
        for name,r in results.items():
            lines.append(f"|{seed}|{card}|{name}|{r['attn_calls']}/{r['ffn_calls']}|{r['macs']/1e12:.4f}|"
                         f"{r['mac_ratio_vs_k3']:.4f}|{r['seconds']:.4f}|{r['ms_per_sample']:.4f}|{r['peak_gib']}|")
    return summary,"\n".join(lines)+"\n"


def aggregate(args):
    seeds = args.seeds
    require(seeds==sorted(set(seeds)) and set(seeds)<={42,43,44},"Expected ordered unique seeds 42–44")
    tag = "dev"+("-".join(map(str,seeds)) if len(seeds)<3 else "42-44")
    out = rank.ROOT/args.run_id/"reports"/tag
    require(out.resolve()==out and not out.exists(),"Existing or unsafe report")
    index = report.index_rows("dev")
    groups = np.array([row["stem_group"] for row in index])
    cells = [load(args.run_id,args.source_run,seed,args.suite,index) for seed in seeds]
    summary,md = summarize(cells,seeds,groups,args.suite)
    summary.update(run_id=args.run_id,source_run=args.source_run,n=len(index),split="dev",
                   hashes={str(s):sha(dt.tr.run_dir(args.run_id,"T1C",s)/"summary.json") for s in seeds})
    out.mkdir(parents=True,exist_ok=False)
    write(out/"summary.json",summary)
    (out/"report.md").write_text(md,encoding="utf8")
    print(out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--source-run",default="t101")
    parser.add_argument("--suite",required=True,choices=SUITES)
    parser.add_argument("--seed",type=int,choices=(42,43,44),default=42)
    parser.add_argument("--report",action="store_true")
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    args = parser.parse_args()
    require(all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*",s) for s in (args.source_run,args.run_id))
            and args.run_id!=args.source_run,"Invalid run ID")
    if args.report:
        aggregate(args)
    else:
        run(args)
