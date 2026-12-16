"""V3-H. Frozen V3D dev interventions or native SDPA observations, seed 42 only."""
import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if "--report" in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import latent_token_model as lm, loop_replay as replay
import rank_audit as rank
from verify_decision import INDEX, digest, read, check, match, intervals

dt = replay.dt
N = 8
CALLS = (*range(6), *range(6,10), *range(6,10), *range(6,10), *range(10,28))
PARTS = dict(prefix=(0,6), step1=(6,10), step2=(10,14), step3=(14,18), suffix=(18,36), last=(35,36))
STAGES = ("embed","prefix","step1","step2","step3","suffix")
SLOTS = tuple(f"R{i+1}" for i in range(N))
REGIONS = ("other","stem","question","options",*SLOTS)
ORDER = tuple(int(i) for i in np.random.default_rng(62194).permutation(N))
VECTORS = ("native","zero","initial","shuffle","mean")
MASKS = ("causal","answer","stem","options","all_out",*SLOTS)
SUITES = ("intervene","observe")


def vector(net, name):
    p = net.reasoning_tokens
    return {"native":lambda:None, "zero":lambda:torch.zeros_like(p), "initial":lambda:net.initial_tokens,
            "shuffle":lambda:p[list(ORDER)], "mean":lambda:p.mean(0,keepdim=True).expand_as(p)}[name]()


def layout(pos, roles):
    """0=template/instruction/pad, 1..3=stem/question/options, 4..11=R1..R8."""
    start = lm.starts(pos)
    col = torch.arange(roles.shape[1]+N,device=roles.device)[None]
    delta = col-start[:,None]
    inside = (delta>=0)&(delta<N)
    source = (col-N*(delta>=N)).clamp_max(roles.shape[1]-1)
    codes = torch.where(inside, 4+delta, roles.long().remainder(4).gather(1,source))
    slots = start[:,None]+torch.arange(N,device=roles.device)[None]
    answer = pos[:, -1:]+N
    return codes, torch.cat([slots,answer],dim=1)


def blocked(name, pos, roles):
    """Delete directed edges. Retain the dropped slot's own self edge."""
    codes, queries = layout(pos, roles)
    mask = lm.causal_mask(pos,roles.shape[1],N).clone()
    col = torch.arange(codes.shape[1], device=pos.device)[None]
    latent = codes >= 4
    if name == "answer":
        q, k = col == queries[:, -1:], latent
    elif name in ("stem","options"):
        q, k = latent, codes == REGIONS.index(name)
    elif name == "all_out":
        q, k = col > queries[:, -2:-1], latent
    elif name in SLOTS:
        q, k = col > queries[:, SLOTS.index(name),None], codes == REGIONS.index(name)
    else:
        check(name == "causal","Invalid mask")
        q, k = torch.zeros_like(latent), latent
    mask[:,0] &= ~(q[:,:,None]&k[:,None,:])
    # Ensure a finite row even if a future mask helper disables padded queries.
    mask[:,0,:,0] |= col > queries[:, -1:]
    check(mask.dtype == torch.bool and bool(mask.any(-1).all()),"Empty SDPA query")
    return mask


def attention(q,k,v,out,scale,selected,queries,codes):
    """Inspect actual post-Q/K-norm, post-RoPE SDPA arguments without changing the forward."""
    with torch.autocast(device_type=q.device.type,enabled=False):
        q, k, v, out = (t.index_select(0,selected).float() for t in (q,k,v,out))
        ix = queries[:,None,:,None].expand(-1,q.shape[1],-1,q.shape[-1])
        q, out = q.gather(2,ix), out.gather(2,ix)
        repeats = q.shape[1]//k.shape[1]
        check(repeats*k.shape[1] == q.shape[1],"Invalid GQA")
        k,v = (t.repeat_interleave(repeats,dim=1) for t in (k,v))
        scores = (q@k.transpose(-1,-2))*scale
        future = torch.arange(k.shape[2],device=k.device)[None,None,None,:] > queries[:,None,:,None]
        p = scores.masked_fill(future,-torch.inf).softmax(-1)
        mass = p@F.one_hot(codes,len(REGIONS))[:,None].float()
        residual = p@v-out
        err = torch.stack([residual.square().sum((1,2,3)),out.square().sum((1,2,3)),
                           residual.abs().amax((1,2,3))],dim=-1)
        return mass,err


@contextmanager
def monitor(net, mask=None, capture=None):
    """Single-process inference only. Verify all 36 real calls, restore the original SDPA."""
    calls, layers = [], []
    original = F.scaled_dot_product_attention
    def intercept(query,key,value,**kw):
        m = kw.get("attn_mask")
        check(not kw.get("dropout_p",0.) and bool(kw["is_causal"]) == (mask is None), "SDPA mode")
        if mask is not None:
            check(m is not None and m.dtype == torch.bool and m.data_ptr() == mask.data_ptr() and
                  m.shape == mask.shape and m.stride() == mask.stride(),"Explicit mask did not reach SDPA")
        else:
            check(m is None, "Native mask changed")
        check(len(layers) == len(calls)+1 and layers[-1] == CALLS[len(calls)],"Unexpected layer order")
        calls.append(layers[-1])
        out = original(query,key,value,**kw)
        if capture is not None:
            capture(query,key,value,out,kw.get("scale") or query.shape[-1]**-.5)
        return out
    with ExitStack() as stack:
        for i,layer in enumerate(net.base.model.layers):
            hook = layer.self_attn.register_forward_pre_hook(lambda module,args,i=i:layers.append(i))
            stack.callback(hook.remove)
        if mask is not None:
            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        F.scaled_dot_product_attention = intercept
        try:
            yield
        finally:
            F.scaled_dot_product_attention = original
    check(tuple(calls) == tuple(layers) == CALLS,"Incomplete SDPA trace")


@torch.no_grad()
def intervene(net, ds, buckets):
    bs,y,_ = ds
    results = {}
    for name in (*VECTORS,*MASKS):
        z = torch.empty(len(y),4,device=y.device)
        with dt.autocast_ctx(y.device):
            for (x,pos,ix),roles in zip(bs,buckets,strict=True):
                mask = blocked(name,pos,roles) if name in MASKS else None
                tokens = vector(net,name) if name in VECTORS else None
                with monitor(net,mask):
                    z[ix] = net(x,pos,3,tokens=tokens,mask=mask).float()
                if name == "all_out":
                    with monitor(net,mask):
                        control = net(x,pos,3,tokens=vector(net,"zero"),mask=mask)
                    check(torch.equal(control,z[ix]),"Blocked latents still influence answer")
        check(bool(torch.isfinite(z).all()),"Nonfinite "+name)
        results[name] = z.cpu().numpy()
        print(name, "finished", flush=True)
    return results


@torch.no_grad()
def observe(net,ds,buckets):
    bs,y,_ = ds
    z = torch.empty(len(y),4,device=y.device)
    indices, states, masses, errors = [],[],[],[]
    for (x,pos,ix),roles in zip(bs,buckets,strict=True):
        selected = torch.where(ix%12==0)[0]
        if not len(selected):
            with dt.autocast_ctx(x.device):
                z[ix] = net(x,pos,3).float()
            continue
        indices.append(ix[selected].cpu())
        codes, queries = layout(pos[selected], roles[selected])
        snapshots, readings = {}, []
        def observer(event,step,h):
            key = event+str(step) if event=="step" else event
            check(key not in snapshots,"Repeated event")
            snapshots[key] = h[selected[:,None],queries[:,:N]].float()
        def capture(*args):
            readings.append(attention(*args,selected,queries,codes))
        with dt.autocast_ctx(x.device), monitor(net,capture=capture):
            z[ix] = net(x,pos,3,observer=observer).float()
        check(tuple(snapshots) == STAGES,"Missing latent states")
        states.append(torch.stack(list(snapshots.values()),1).cpu())
        masses.append(torch.stack([m for m,_ in readings],1).cpu())
        errors.append(torch.stack([e for _,e in readings],1).cpu())
    index = torch.cat(indices)
    order = index.argsort()
    return dict(native=z.cpu().numpy(),sample=index[order].numpy(),
                **{name:torch.cat(parts)[order].numpy() for name,parts in
                   (("states",states),("mass",masses),("error",errors))})


def source(run, index):
    folder = dt.tr.run_dir(run,"V3D",42)
    check(folder.resolve() == folder and len(index) == 1562,"Unsafe source or unexpected dev size")
    cfg,t,ev = (read(folder/name) for name in ("config.json","train.json","eval_dev.json"))
    files = {name:digest(folder/name) for name in ("best.pt","config.json","train.json","eval_dev.json",
                                                  "dev.npz","initial.npz","candidates.npz")}
    for doc in (cfg,t,ev):
        match(doc, run_id=run, arm="V3D", seed=42, params=596058112, new_params=8192, deterministic=True)
    match(cfg, smoke=False, short=False, arm_spec=lm.ARMS["V3D"], **lm.ARMS["V3D"])
    match(cfg["hyperparameters"], micro_scale=1., schedule_steps=801, selection_steps=[267,534,801])
    for doc in (t,ev):
        match(doc, config_sha256=files["config.json"], checkpoint_sha256=files["best.pt"],
              candidates_sha256=files["candidates.npz"])
    match(t, updates=801, selection_k=3, smoke=False, short=False)
    check(len(t["history"])==3,"Missing epochs")
    best = max(range(3),key=lambda i:(t["history"][i]["dev"]["correct"],-t["history"][i]["dev"]["nll"]))
    match(t, chosen=best+1, chosen_step=267*(best+1))
    match(ev, split="dev", n=len(index), budgets=[1,2,3], exact_selected=True, eval_index_sha256=digest(INDEX),
          train_sha256=files["train.json"], dev_sha256=files["dev.npz"], initial_sha256=files["initial.npz"],
          source_sha256=cfg["source_sha256"], model_sha256=cfg["model_sha256"], precision=cfg["precision"])
    for name,h in cfg["source_sha256"].items():
        check(digest(dt.tr.ROOT/name)==h, "Changed training source "+name)
    with np.load(folder/"dev.npz",allow_pickle=False) as data:
        ids,y,z = data["ids"],data["gold"],data["logits"]
        rank.report.validate_score_arrays(ids,y,z,index,[1,2,3])
    with np.load(folder/"candidates.npz",allow_pickle=False) as data:
        check(np.array_equal(data["logits"][:,best],z[:,2]) and np.array_equal(data["ids"],ids)
              and np.array_equal(data["gold"],y),"Selected epoch changed")
    with np.load(folder/"initial.npz",allow_pickle=False) as data:
        check(np.array_equal(data["ids"],ids) and np.array_equal(data["gold"],y)
              and int(data["budget"])==3,"Initial reference changed")
        initial = data["logits"]
    return folder, cfg, ev, files, dict(native=z[:,2],initial=initial)


def scripts():
    return {f:digest(HERE/f) for f in ("latent_token_diagnostics.py","loop_replay.py","rank_audit.py",
                                        "verify_decision.py","permutation.py")}


def validate(suite, arrays, expected, index):
    y = np.array([r["answer"] for r in index])
    for key, ref in dict(ids=np.array([r["example_id"] for r in index]), gold=y,
                         groups=np.array([r["stem_group"] for r in index])).items():
        check(np.array_equal(arrays[key],ref),"Changed "+key)
    check(np.array_equal(arrays["native"],expected["native"]),"Native K3 drift")
    check(arrays["role_counts"].shape==(len(y),4) and (arrays["role_counts"]>0).all(),"Missing role")
    if suite=="intervene":
        check(np.array_equal(arrays["initial"],expected["initial"]),"Initial intervention drift")
        for key in (*VECTORS,*MASKS):
            check(arrays[key].shape==(len(y),4) and np.isfinite(arrays[key]).all(),"Bad scores "+key)
        return
    sample = np.arange(0,len(y),12)
    check(np.array_equal(arrays["sample"],sample),"Sample changed")
    m, e, h = arrays["mass"],arrays["error"],arrays["states"]
    check(m.shape==(len(sample),len(CALLS),16,N+1,len(REGIONS)) and (m>=0).all()
          and np.allclose(m.sum(-1),1.,atol=3e-6),"Invalid attention mass")
    check(np.triu(m[...,:N,4:],1).max()==0,"Future attention")
    check(h.shape==(len(sample),len(STAGES),N,1024) and np.isfinite(h).all() and
          np.all(h[:,0]==h[:1,0]),"Unexpected hidden state")
    check(e.shape==(len(sample),len(CALLS),3) and np.isfinite(e).all() and (e>=0).all()
          and (e[:,:,1].sum(0)>0).all() and (e[:,:,0].sum(0)<.03**2*e[:,:,1].sum(0)).all(),
          "Attention reconstruction exceeds 3% relative norm in a layer")


def run(args, out):
    from attention import latent_token_train as train
    gpu = train.card()
    device = replay.setup(42)
    rows = replay.dev_rows()
    index = dt.check_dev(rows)
    src, cfg, ev, hashes, expected = source(args.source_run,index)
    info = train.provenance(device,lm.ARMS["V3D"])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,base = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = lm.LatentModel(base,"V3D",42).to(device)
    initial = net.initial_tokens.clone()
    dt.reload_model(net,src/"best.pt").requires_grad_(False)
    check(net.base.config._attn_implementation == "sdpa" and torch.equal(initial,net.initial_tokens),"Model mismatch")
    match(cfg["initialization"],sha256=train.tensor_sha(initial))
    match(ev["tokens"],sha256=train.tensor_sha(net.reasoning_tokens))
    ds = dt.make_batches(rows,tok,device)
    lm.validate_batches(ds)
    buckets,counts = replay.role_batches(rows,tok,ds[0])
    check(len(ds[0])==36 and ds[2]==323547, "Changed packing")
    dt.sync(device,reset=True)
    start = time.perf_counter()
    arrays = (intervene if args.suite=="intervene" else observe)(net,ds,buckets)
    dt.sync(device)
    seconds = time.perf_counter()-start
    arrays.update(ids=np.array([r["example_id"] for r in index]),gold=ds[1].cpu().numpy(),
                  groups=np.array([r["stem_group"] for r in index]),role_counts=counts)
    validate(args.suite,arrays,expected,index)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    rank.write(out/"summary.json",dict(run_id=args.run_id,source_run=args.source_run,suite=args.suite,
               arm="V3D",seed=42,k=3,split="dev",n=len(index),exact_native=True,source_hashes=hashes,
               scripts=scripts(),card=gpu,environment=info["environment"],index_sha256=digest(INDEX),
               scores_sha256=digest(out/"scores.npz"),seconds=seconds,peak_gib=dt.peak(device),
               layers=list(CALLS),states=list(STAGES),regions=list(REGIONS),permutation=list(ORDER),
               mask_backend="MATH" if args.suite=="intervene" else None))
    print(out,"verified native K3",seconds,flush=True)


def diversity(h,prev=None):
    """One [latent position, feature] matrix per item. No inter-item centering for rank."""
    h = h.astype(np.float64)
    norm = np.linalg.norm(h,axis=2)
    unit = h/np.maximum(norm[:,:,None],1e-30)
    cosine = unit@unit.transpose(0,2,1)
    gram = h@h.transpose(0,2,1)
    s = np.sqrt(np.maximum(np.linalg.eigvalsh(gram),0))
    p = s/np.maximum(s.sum(1,keepdims=True),1e-30)
    erank = np.exp(-(p*np.log(np.maximum(p,1e-30))).sum(1))
    erank[norm.sum(1)==0] = 0.
    variance = h.var(axis=0).mean(axis=1)
    total = (h*h).mean(axis=(0,2))
    result = dict(mean_cosine=float(cosine[:,np.triu_indices(N,1)[0],np.triu_indices(N,1)[1]].mean()),
                  pairwise=cosine.mean(0).tolist(),effective_rank=float(erank.mean()),
                  l2=norm.mean(0).tolist(),input_variance=variance.tolist(),
                  input_variance_fraction=(variance/np.maximum(total,1e-30)).tolist())
    if prev is not None:
        prev = prev.astype(np.float64)
        size = np.maximum(np.linalg.norm(prev,axis=2),1e-30)
        delta = np.linalg.norm(h-prev,axis=2)
        result.update(update_l2=delta.mean(0).tolist(),relative_update=(delta/size).mean(0).tolist(),
                      previous_cosine=((unit*prev).sum(2)/size).mean(0).tolist())
    return result


def readings(m):
    # Rows are R1..R8 and the decision. Columns are REGIONS. Average
    # across queries only for summaries of the eight latent queries.
    latent = m[:N].mean(0)
    return dict(stem=float(latent[1]),question=float(latent[2]),options=float(latent[3]),
                latent=float(latent[4:].sum()),other=float(latent[0]),
                answer_to_latent=float(m[N,4:].sum()),answer_by_slot=m[N,4:].tolist(),
                query_by_region=m.tolist())


def observation_stats(a):
    sample = a["sample"]
    hit = a["native"][sample].argmax(1)==a["gold"][sample]
    h = a["states"]
    mass = a["mass"].mean(2,dtype=np.float64)
    e = a["error"].astype(np.float64)
    relative = np.sqrt(e[:,:,0].sum(0)/np.maximum(e[:,:,1].sum(0),1e-30))
    result = dict(reconstruction_relative_norm=relative.tolist(),max_abs=float(e[:,:,2].max()),groups={})
    for key,keep in (("all",np.ones_like(hit)),("correct",hit),("wrong",~hit)):
        if not keep.any():
            continue
        values = mass[keep].mean(0)
        states = {name:diversity(h[keep,j],h[keep,j-1] if j else None) for j,name in enumerate(STAGES)}
        result["groups"][key] = dict(n=int(keep.sum()),states=states,
            mean_role_lengths=a["role_counts"][sample[keep]].mean(0).tolist(),
            phases={k:readings(values[lo:hi].mean(0)) for k,(lo,hi) in PARTS.items()},
            calls=[dict(call=j+1,layer=idx,**readings(values[j])) for j,idx in enumerate(CALLS)])
    return result


def intervention_stats(a):
    y = a["gold"]
    scores = {key:rank.rank_scores(a[key],y) for key in (*VECTORS,*MASKS)}
    result = {}
    for key,s in scores.items():
        control = "native" if key in VECTORS or key=="causal" else "causal"
        ref = scores[control]
        diff = (s["rank"]==1).astype(int)-(ref["rank"]==1)
        delta = a[key].astype(float)-a[control]
        result[key] = dict(control=control,correct=int((s["rank"]==1).sum()),
                           metrics=rank.metrics(s),paired=rank.transitions(ref,s),
                           ci95=intervals(diff[None],a["groups"])[0],net=int(diff.sum()),
                           logit_mean_abs=float(abs(delta).mean()),logit_max_abs=float(abs(delta).max()),
                           logit_changed=int(np.any(delta!=0,axis=1).sum()),
                           probability_tv=float(np.abs(distribution(a[key])-distribution(a[control])).sum(1).mean()/2))
    return result


def distribution(z):
    p = np.exp(z.astype(np.float64)-z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def observation_text(s):
    lines = ["## 每轮隐藏状态", "",
             "从原序第 0、12、24…1560 行取样，按原模型 K3 答案分组。每题用未中心化的八行矩阵，"
             "两两余弦平均不含对角线，有效秩为归一化奇异值分布熵的指数。"
             "跨题方差对每位置每维取总体方差再平均。方差占比先按位置除以该位置的二阶矩。"
             "更新按题和位置计算相对上一阶段的 L2 差与余弦。各轮状态为阻尼写回后，后缀取末层归一化前。", "",
             "|组|题数|阶段|L2|两两余弦|有效秩|跨题方差|方差占比|更新L2|相对更新|相邻余弦|",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for group,row in s["groups"].items():
        for key,d in row["states"].items():
            fields = ("l2","mean_cosine","effective_rank","input_variance","input_variance_fraction",
                      "update_l2","relative_update","previous_cosine")
            vals = [f"{np.mean(d[k]):.6g}" if k in d else "—" for k in fields]
            lines.append(f"|{group}|{row['n']}|{key}|"+ "|".join(vals)+"|")
    lines.extend(["", "## 直接注意力质量占比（%）", "",
                  "在原生 SDPA 入口截取经过 Q/K 归一化及 RoPE 的实际张量，按 GQA 头组展开，"
                  "FP32 重建查询的因果 softmax 和加权 V，逐调用核对原生 SDPA 输出。"
                  f"36 次调用中最大的相对 L2 误差 {max(s['reconstruction_relative_norm']):.6g}，"
                  f"最大元素绝对误差 {s['max_abs']:.6g}。", "",
                  "题干、问题、选项按原文字符偏移重合划分，选项含字母和标点。其他含指令和模板。"
                  "各题、各头、各层等权。前五列质量对八个隐式查询等权，末列仅取答案末位查询。"
                  "区域未按长度归一。prefix 为 0–5 层，step1–3 各含 6–9 层，suffix 为 10–27 层，"
                  "last 另列其中第 27 层。权重只描述直接读取，不能单独说明因果贡献或逻辑分工。", "",
                  "|组|阶段|题干|问题|选项|隐式位置|其他|答案读隐式位置|","|---|---|---|---|---|---|---|---|"])
    for group,row in s["groups"].items():
        for key,d in row["phases"].items():
            vals = [f"{100*d[k]:.4f}" for k in ("stem","question","options","latent","other","answer_to_latent")]
            lines.append(f"|{group}|{key}|"+ "|".join(vals)+"|")
    lines.extend(["","## 答案末位查询对各位置的直接注意力（%）","",
                  "|组|阶段|"+"|".join(SLOTS)+"|","|"+"---|"*(N+2)])
    for group,row in s["groups"].items():
        for key,d in row["phases"].items():
            lines.append(f"|{group}|{key}|"+ "|".join(f"{100*v:.4f}" for v in d["answer_by_slot"])+"|")
    lines.extend(["","完整逐调用、逐位置结果见 summary.json。scores.npz 保存 131 题的六阶段状态和逐头区域注意力。"])
    return lines


def intervention_text(s):
    lines = ["## 全开发集 K3 干预", "",
             "两套匹配对照。输入替换采用原生 SDPA，固定重排为 " + "、".join(SLOTS[i] for i in ORDER) +
             "。初值重放与原始归档逐值相同。所有显式掩码使用相同原批形状、布尔因果掩码和 SDPA MATH 后端。"
             "causal 对 native 的差异反映实现路径变化，其他掩码均对 causal 比较。", "",
             "answer 仅屏蔽答案末位直接读隐式位置。stem、options 分别阻断所有隐式查询读取题干、选项。"
             "R1–R8 分别阻断指定位置向其后所有查询的输出，保留该位置自读。all_out 屏蔽整个模板后缀读取全部隐式位置，"
             "另以零向量复算，逐值确认输出不受向量内容影响。上述掩码覆盖 28 层及共享块全部重复调用，共 36 次。"
             "直接边屏蔽仍可能保留间接信息路径。固定长度干预不等于删除位置并重训。", "",
             "改对错按对照到干预计。置信区间为总准确率差，按题干配对有放回抽样 10,000 次（62194）。"
             "概率总变差为两组四选项概率绝对差和的一半再跨题平均。单种子探索，未校正多重比较。", "",
             "|干预|对照|正确|准确率%|Top2%|NLL|Brier|改对|改错|净增|差pp|95%区间|换答|平均绝对logit差|概率总变差|",
             "|"+"---|"*15]
    for key,r in s.items():
        p,m = r["paired"],r["metrics"]
        lines.append(f"|{key}|{r['control']}|{r['correct']}|{m['top1']*100:.3f}|{m['top2']*100:.3f}|"
                     f"{m['nll']:.5f}|{m['brier']:.5f}|{p['fixed']}|{p['spoiled']}|{r['net']:+d}|"
                     f"{p['delta_pp']:+.4f}|{r['ci95']}|{p['changed']}|{r['logit_mean_abs']:.5g}|{r['probability_tv']:.5g}|")
    return lines


def report(args,out,folder):
    index = dt.index_rows("dev")
    _,cfg,_,hashes,expected = source(args.source_run,index)
    meta = read(out/"summary.json")
    match(meta,run_id=args.run_id,source_run=args.source_run,suite=args.suite,arm="V3D",seed=42,k=3,split="dev",
          n=len(index),exact_native=True,source_hashes=hashes,scripts=scripts(),index_sha256=digest(INDEX),
          scores_sha256=digest(out/"scores.npz"),layers=list(CALLS),states=list(STAGES),
          regions=list(REGIONS),permutation=list(ORDER),mask_backend="MATH" if args.suite=="intervene" else None)
    gpu = meta["card"]
    check(replay.audit.CARDS[gpu["uuid"]]==gpu["physical_index"] in (3,4),"Unexpected GPU")
    match(meta["environment"],visible_devices_env=gpu["uuid"])
    check(rank.report._environment(meta["environment"])==rank.report._environment(cfg["environment"]),"Environment")
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        arrays = dict(f)
    validate(args.suite,arrays,expected,index)
    lines = ["# V3-H · 冻结隐式位置诊断", "",
             f"来源 {args.source_run}/V3D/s42，物理卡 {gpu['physical_index']}。"
             "全部 1,562 道开发题按原批原序复现 K3 得分。当前检查点已用同一开发集选轮。",""]
    if args.suite=="intervene":
        result = intervention_stats(arrays)
        lines.extend(intervention_text(result))
    else:
        result = observation_stats(arrays)
        lines.extend(observation_text(result))
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"report.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    rank.write(folder/"summary.json",dict(metadata=meta,results=result,report_sha256=digest(folder/"report.md")))
    print(folder/"report.md")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=SUITES,required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--source-run",default="latent_token01")
    parser.add_argument("--seed",type=int,choices=[42],default=42)
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    out = dt.tr.run_dir(args.run_id,"V3D",42)
    folder = out.parents[1]/"reports/dev42"
    check(args.run_id not in ("reference",args.source_run) and out.resolve()==out and folder.resolve()==folder,
          "Unsafe destination")
    if args.report:
        check(not folder.exists(),"Existing report")
        report(args,out,folder)
    else:
        check(not out.exists(),"Existing diagnostic")
        run(args,out)
