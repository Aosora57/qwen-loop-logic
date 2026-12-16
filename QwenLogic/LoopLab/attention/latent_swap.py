"""V4-0B. Paired V3D K3 dev swaps. No optimizer, parameter edits or modified masks."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
    if "--report" in sys.argv:
        os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
import latent_token_diagnostics as diag
from verify_decision import ROOT, INDEX, check, match, read, digest

dt, lm, rank = diag.dt, diag.lm, diag.rank
POINTS = ("input","step1","step2","step3","before27","after27")
KINDS = ("self","random","same","different")
MODES = ("direct","mean","norm")
SOURCES = {"latent_token01/V3D":("3bd7d39425a983e5cac4e19f518906512d75a8f8e653d3e0706ccc154d67d3b6",
                                "e98a105ba9ff654cc92b8be4f469b99a31e4af88fcbdf4a0c068c6aaf80c5dcf"),
           "t101/T1C":("d6bb1061b1918298a06b457fe6eee20c830964907dd97d57bae117c6bf25640e",
                       "1468e504c7ff5d5559b76492794aa2358b8c70eee079e66ff1eb3e5d031fef35")}


def pairs(lengths, groups, gold):
    """Draw uniformly among closest eligible stems. Pairing is fixed before swaps."""
    rng = np.random.default_rng(62194)
    result = np.tile(np.arange(len(lengths)), (len(KINDS),1))
    for j,kind in enumerate(KINDS[1:],1):
        for i,length in enumerate(lengths):
            allowed = groups != groups[i]
            if kind != "random":
                allowed &= (gold == gold[i]) if kind=="same" else (gold != gold[i])
            candidates = np.flatnonzero(allowed)
            check(len(candidates)>0,"No eligible donor")
            diff = abs(lengths[candidates]-length)
            result[j,i] = rng.choice(candidates[diff==diff.min()])
    return result


def locations(pos):
    return (torch.arange(len(pos),device=pos.device)[:,None],
            lm.starts(pos)[:,None]+torch.arange(8,device=pos.device)[None])


def replace(h, loc, donor, mode):
    if mode=="mean":
        value = donor.float().mean(1,keepdim=True).expand_as(donor)
    elif mode=="norm":
        target = h[loc].float().norm(dim=-1,keepdim=True)
        source = donor.float().norm(dim=-1,keepdim=True)
        value = donor.float()*(target/source.clamp_min(1e-30))
    else:
        check(mode=="direct","Bad swap mode")
        value = donor
    result = h.clone()
    result[loc] = value.to(h.dtype)
    return result


def trace(net,x,pos):
    saved = {}
    def observe(event,step,h):
        if event == "prefix":
            return
        key = "step"+str(step) if event=="step" else {"embed":"input","suffix":"after27"}[event]
        saved[key] = h
    def before_last(module,args,kwargs):
        saved["before27"] = args[0]
        saved["rope"] = kwargs["position_embeddings"]
        saved["pos"] = kwargs["position_ids"]
    hook = net.base.model.layers[27].register_forward_pre_hook(before_last,with_kwargs=True)
    try:
        z = net(x,pos,3,observer=observe)
    finally:
        hook.remove()
    return z,saved


def resume(net,point,h,cache,pos):
    """Start after the replaced state. Reuse the recipient's exact rotary tables."""
    pe,p = cache["rope"],cache["pos"]
    stage = POINTS.index(point)
    if stage==0:
        h = net.segment(h,0,6,pe,p)
    for _ in range(stage,3):
        q = net.segment(h,6,10,pe,p)
        h = torch.lerp(h.float(),q.float(),1./3).to(q.dtype)
    if stage<=3:
        h = net.segment(h,10,28,pe,p)
    elif point=="before27":
        h = net.segment(h,27,28,pe,p)
    idx = torch.arange(len(h),device=h.device)
    last = net.base.model.norm(h[idx,pos[:,-1]+8])
    with torch.autocast(device_type=h.device.type,enabled=False):
        return last.float()@net.base.lm_head.weight[32:36].float().T


@torch.no_grad()
def replay(net,batches,donors,expected):
    device = batches[0][0].device
    n = len(expected)
    check(not net.training and net.n_tokens==8 and donors.shape==(len(KINDS),n),"Wrong swap setup")
    native = torch.empty((n,4),device=device)
    donor_ix = torch.as_tensor(donors,device=device)
    slots = {}
    with dt.autocast_ctx(device):
        for x,pos,ix in batches:
            z,cache = trace(net,x,pos)
            native[ix] = z
            loc = locations(pos)
            for key in POINTS:
                h = cache[key]
                if key not in slots:
                    slots[key] = h.new_empty((n,8,h.shape[-1]))
                slots[key][ix] = h[loc]
        check(np.array_equal(native.cpu().numpy(),expected),"Native K3 differs from archive")
        check(torch.equal(slots["input"],slots["input"][:1].expand_as(slots["input"])),"Input rows differ")
        check(all(bool((s.float().norm(dim=-1)>0).all()) for s in slots.values()),"Undefined norm match")
        scores = torch.empty((len(POINTS),len(KINDS),len(MODES),n,4),device=device)
        for b,(x,pos,ix) in enumerate(batches):
            z,cache = trace(net,x,pos)
            check(torch.equal(z,native[ix]),"Nonrepeatable baseline")
            loc = locations(pos)
            for a,key in enumerate(POINTS):
                for j,ids in enumerate(donor_ix):
                    donor = slots[key][ids[ix]]
                    for k,mode in enumerate(MODES):
                        values = replace(cache[key],loc,donor,mode)
                        scores[a,j,k,ix] = resume(net,key,values,cache,pos)
            if b%4==0 or b==len(batches)-1:
                print("complete",b+1,"of",len(batches),flush=True)
    result = scores.cpu().numpy()
    controls(result,expected)
    return result


def controls(z,native):
    check(z.shape==(len(POINTS),len(KINDS),len(MODES),len(native),4) and
          z.dtype==np.float32 and np.isfinite(z).all(),"Unexpected logits")
    check((z[:,0,(0,2)]==native).all(),"Self direct or norm swap drift")
    check((z[0,:,(0,2)]==native).all(),"Input direct or norm swap drift")
    check((z[0,:,1]==z[0,0,1]).all(),"Input donor mean differs from own mean")
    check((z[-1]==native).all(),"Last hidden rows unexpectedly influence readout")


def archive():
    index = dt.index_rows("dev")
    path,cfg,ev,files,_ = diag.source("latent_token01",index)
    data = dict(ids=np.array([r["example_id"] for r in index]),gold=np.array([r["answer"] for r in index]),
                groups=np.array([r["stem_group"] for r in index]))
    for key,(src,(sha_z,sha_pt)) in zip(("v3d","t1c"),SOURCES.items(),strict=True):
        folder = ROOT/src/"s42"
        actual = (files["dev.npz"],files["best.pt"]) if key=="v3d" else (digest(folder/"dev.npz"),digest(folder/"best.pt"))
        check(actual==(sha_z,sha_pt),"Reference changed: "+key)
        with np.load(folder/"dev.npz",allow_pickle=False) as f:
            rank.report.validate_score_arrays(f["ids"],f["gold"],f["logits"],index,[1,2,3])
            data[key] = f["logits"]
    return path,cfg,ev,files,data


def run(run_id,out):
    from attention import latent_token_train as train
    gpu = train.card()
    device = diag.replay.setup(42)
    path,cfg,ev,files,a = archive()
    info = train.provenance(device,lm.ARMS["V3D"])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,base = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = lm.LatentModel(base,"V3D",42).to(device)
    dt.reload_model(net,path/"best.pt").requires_grad_(False)
    match(ev["tokens"],sha256=train.tensor_sha(net.reasoning_tokens))
    check(net.base.config._attn_implementation=="sdpa","Changed native attention")
    rows = diag.replay.dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    lm.validate_batches(ds)
    check(len(ds[0])==36 and ds[2]==323547,"Changed dev batching")
    lengths = np.zeros(len(rows),dtype=int)
    for _,pos,ix in ds[0]:
        lengths[ix.tolist()] = pos[:,-1].cpu().numpy()+1
    donors = pairs(lengths,a["groups"],a["gold"])
    dt.sync(device,reset=True)
    started = time.perf_counter()
    scores = replay(net,ds[0],donors,a["v3d"][:,2])
    dt.sync(device)
    elapsed = time.perf_counter()-started
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as fp:
        np.savez_compressed(fp,**a,lengths=lengths,donors=donors,scores=scores,
                            points=np.array(POINTS),kinds=np.array(KINDS),modes=np.array(MODES))
    rank.write(out/"summary.json",dict(run_id=run_id,source_run="latent_token01",arm="V3D",seed=42,k=3,
               split="dev",n=len(rows),card=gpu,environment=info["environment"],exact_native=True,
               files=files,index_sha256=digest(INDEX),scripts=hashes(),seconds=elapsed,peak_gib=dt.peak(device),
               scores_sha256=digest(out/"scores.npz")))
    print(out/"scores.npz",elapsed,flush=True)


def hashes():
    return dict(diag.scripts(),**{"latent_swap.py":digest(Path(__file__))})


def assignment_stats(lengths,groups,y,donors):
    result = {}
    for name,ix in zip(KINDS,donors,strict=True):
        d = abs(lengths-lengths[ix])
        counts = np.bincount(ix,minlength=len(y))
        result[name] = dict(unique_used=int((counts>0).sum()),reused=int((counts>1).sum()),max_uses=int(counts.max()),
                            same_index=int((ix==np.arange(len(y))).sum()),same_group=int((groups==groups[ix]).sum()),
                            same_label=int((y==y[ix]).sum()),mean_abs_length=float(d.mean()),median=float(np.median(d)),
                            max_abs_length=int(d.max()),equal_length=int((d==0).sum()))
    return result


def shifts(z,before,y,donor_label):
    """Compare a swap with native K3, or with own mean broadcast."""
    def logp(x):
        a = x.astype(float)-x.max(1,keepdims=True)
        return a-np.log(np.exp(a).sum(1,keepdims=True))
    l0,l1 = logp(before),logp(z)
    p0,p1 = np.exp(l0),np.exp(l1)
    orig,pred = before.argmax(1),z.argmax(1)
    def movement(target):
        before_hit,after_hit = orig==target,pred==target
        d = (p1-p0)[np.arange(len(y)),target]
        return dict(delta=float(d.mean()),toward=int((~before_hit&after_hit).sum()),
                    away=int((before_hit&~after_hit).sum()),higher=int((d>0).sum()),lower=int((d<0).sum()))
    delta = np.linalg.norm(z.astype(float)-before,axis=1)
    base = np.linalg.norm(before.astype(float),axis=1)
    return dict(relative_logits=float(np.mean(delta/np.maximum(base,1e-30))),
                kl=float((p0*(l0-l1)).sum(1).mean()),changed=int((pred!=orig).sum()),
                flip_rate=float((pred!=orig).mean()),max_abs=float(np.abs(z-before).max()),
                truth=movement(y),donor=movement(donor_label),changed_logits=int((delta>0).sum()))


def compare(hit,ref):
    union = int((~hit|~ref).sum())
    overlap = int((~hit&~ref).sum())
    return dict(fixed=int((hit&~ref).sum()),spoiled=int((~hit&ref).sum()),net=int(hit.sum()-ref.sum()),
                pp=float(100*(hit.mean()-ref.mean())),wrong_both=overlap,wrong_union=union,
                error_jaccard=overlap/union if union else None)


def bootstrap(groups,columns):
    # Fixed assignments. Exactly the same group draws and denominators for every contrast.
    _,ix,n = np.unique(groups,return_inverse=True,return_counts=True)
    sums = np.zeros((len(n),len(columns)))
    np.add.at(sums,ix,np.stack(columns,axis=1))
    rng = np.random.default_rng(62194)
    samples = np.empty((10000,len(columns)))
    for start in range(0,10000,250):
        draw = rng.choice(len(n),size=(250,len(n)),replace=True)
        offsets = draw+np.arange(len(draw))[:,None]*len(n)
        counts = np.bincount(offsets.ravel(),minlength=draw.size).reshape(draw.shape).astype(float)
        samples[start:start+250] = counts@sums/(counts@n)[:,None]
    return np.percentile(samples,[2.5,97.5],axis=0).T


def analyze(a):
    z,y,groups = a["scores"],a["gold"],a["groups"]
    native,baseline = a["v3d"][:,2],a["t1c"][:,2]
    v3hit,t1hit = native.argmax(1)==y,baseline.argmax(1)==y
    shallow_wrong = (a["v3d"][:,:2].argmax(2)!=y[:,None]).all(1)
    result = dict(assignments=assignment_stats(a["lengths"],groups,y,a["donors"]),rows=[])
    for key in ("v3d","t1c"):
        zz = a[key]
        result[key] = dict(metrics=rank.metrics(rank.rank_scores(zz[:,2],y)),
                           persistent=int((zz.argmax(2)!=y[:,None]).all(1).sum()))
    columns,targets = [],[]
    def add(values,record,key,scale):
        columns.append(values)
        targets.append((record,key,scale))
    for i,point in enumerate(POINTS):
        for j,kind in enumerate(KINDS):
            donor = y[a["donors"][j]]
            for k,mode in enumerate(MODES):
                item = z[i,j,k]
                hit = item.argmax(1)==y
                row = dict(point=point,kind=kind,mode=mode,correct=int(hit.sum()),
                           metrics=rank.metrics(rank.rank_scores(item,y)),persistent=int((~hit&shallow_wrong).sum()),
                           vs_native=compare(hit,v3hit),vs_t1c=compare(hit,t1hit),effect=shifts(item,native,y,donor))
                add(hit.astype(int)-v3hit,row["vs_native"],"ci95",100)
                add(hit.astype(int)-t1hit,row["vs_t1c"],"ci95",100)
                if mode=="mean":
                    ref = z[i,0,k]
                    own = ref.argmax(1)==y
                    row.update(vs_self_mean=compare(hit,own),mean_effect=shifts(item,ref,y,donor))
                    add(hit.astype(int)-own,row["vs_self_mean"],"ci95",100)
                # Same-label swaps cannot separate movement to donor from movement to recipient truth.
                if kind=="different":
                    for key,ref in [("effect",native)]+([("mean_effect",z[i,0,k])] if mode=="mean" else []):
                        change = diag.distribution(item)-diag.distribution(ref)
                        add(change[np.arange(len(y)),donor],row[key]["donor"],"ci95",1)
                result["rows"].append(row)
    for bounds,(record,key,scale) in zip(bootstrap(groups,columns),targets,strict=True):
        record[key] = (bounds*scale).round(7).tolist()
    return result


def render(s):
    meta = s["metadata"]
    lines = ["# V4-0B · 冻结 V3-D 隐式行交换", "",
             f"种子 42，开发集 1,562 题，物理卡 {meta['card']['physical_index']}。原生 K3 分数逐值复现。"
             f"两趟缓存与下游回放合计 {meta['seconds']:.2f} 秒，峰值 {meta['peak_gib']:.3f} GiB。"
             "此耗时包含全部干预，不能当作单次推理时延。无训练更新。", "",
             "每题用原始有效 token 长度匹配。除自身对照，供体与受体题干组不同。"
             "在满足条件的最小绝对长度差候选题中均匀抽取，允许复用，固定随机数 62194。"
             "按 random、same、different 顺序分别对应无标签限制、同标签和异标签。"
             "标签仅用于离线构造干预和统计。所有交换点和方式沿用同一供体表。", "",
             "|供体|不同供体数|多次使用数|最多复用次数|自身|同题干|同标签|等长|平均长度差绝对值|最大值|",
             "|"+"---|"*10]
    for key,m in s["assignments"].items():
        lines.append(f"|{key}|{m['unique_used']}|{m['reused']}|{m['max_uses']}|{m['same_index']}|"
                     f"{m['same_group']}|{m['same_label']}|{m['equal_length']}|{m['mean_abs_length']:.3f}|{m['max_abs_length']}|")
    lines.extend(["","八行取自各题实际插入点，保留受体其余位置、RoPE、因果内核和批形。"
                  "input 在输入拼接后，step1–3 在各次阻尼写回后，before27 和 after27 在零基末层 27 前后。"
                  "direct 原样替换，mean 供体八行均值广播，norm 供体逐行按受体范数缩放。"
                  "均值与范数用 FP32 算后回写主干精度。只交换一次，先前写入后缀的信息仍可保留。", "",
                  "直接及范数匹配自换、输入直接或范数匹配跨题交换、末层后所有交换均与原始分数逐值一致。"
                  "输入各供体均值与自身均值逐值一致。均值广播改变行身份，需另看对自身均值的差。", "",
                  "## 异标签供体的方向", "",
                  "概率为四项 softmax。转入指原预测不同于供体正确标签，干预后改选该标签，转出方向相反。"
                  "同标签组无法独立识别方向。单次交换的敏感度不能证明真实推理收益。", "",
                  "|交换点|方式|参照|供体概率差|95%区间|转入|转出|真值概率差|换答|", "|"+"---|"*9])
    for r in s["rows"]:
        if r["kind"]!="different":
            continue
        for key,ref in (("effect","原生"),("mean_effect","自身均值")):
            if key in r:
                m = r[key]
                d = m["donor"]
                lines.append(f"|{r['point']}|{r['mode']}|{ref}|{d['delta']:+.7f}|{d['ci95']}|"
                             f"{d['toward']}|{d['away']}|{m['truth']['delta']:+.7f}|{m['changed']}|")
    lines.extend(["","## 全部干预相对原生 K3", "",
                  "所有区间固定供体，按受体题干组配对重抽 10,000 次（62194）。"
                  "区间不含训练随机性或供体重抽，复用供体可能引入额外相关性。检查点已用开发集选轮，"
                  "未校正多重比较，不能外推独立泛化。相对变化为每题 logit 差 L2 除以原 L2 后平均，"
                  "KL 从原分布到干预分布，以 nat 计。", "",
                  "|点|供体|方式|相对变化|KL|换答|翻转%|真值概率差|供体概率差|转入|转出|", "|"+"---|"*11])
    for r in s["rows"]:
        m = r["effect"]
        d = m["donor"]
        lines.append(f"|{r['point']}|{r['kind']}|{r['mode']}|{m['relative_logits']:.6g}|{m['kl']:.6g}|"
                     f"{m['changed']}|{100*m['flip_rate']:.3f}|{m['truth']['delta']:+.7f}|{d['delta']:+.7f}|{d['toward']}|{d['away']}|")
    lines.extend(["","## 准确率与错误交集", ""])
    for k in ("v3d","t1c"):
        m = s[k]["metrics"]
        lines.append(f"- {k} K3 原始正确 {m['rank_counts'][0]}，准确率 {100*m['top1']:.3f}%，"
                     f"NLL {m['nll']:.5f}，Brier {m['brier']:.5f}，三个预算均错 {s[k]['persistent']}。")
    lines.extend(["","持续错指固定 V3-D 的 K1、K2 与干预 K3 均答错。改对、改错、差值区间和 Jaccard 对原生 V3-D。"
                  "尾两列对 T1-C K3。完整配对和自身均值对照见 summary.json。", "",
                  "|点|供体|方式|正确|准确率%|NLL|Brier|改对|改错|差pp|95%区间|错误Jaccard|持续错|对T1C改对|改错|",
                  "|"+"---|"*15])
    for r in s["rows"]:
        m,v,t = r["metrics"],r["vs_native"],r["vs_t1c"]
        lines.append(f"|{r['point']}|{r['kind']}|{r['mode']}|{r['correct']}|{100*m['top1']:.3f}|"
                     f"{m['nll']:.5f}|{m['brier']:.5f}|{v['fixed']}|{v['spoiled']}|{v['pp']:+.4f}|"
                     f"{v['ci95']}|{v['error_jaccard']:.5f}|{r['persistent']}|{t['fixed']}|{t['spoiled']}|")
    return "\n".join(lines)+"\n"


def report(run_id,out,folder):
    _,cfg,_,files,original = archive()
    meta = read(out/"summary.json")
    match(meta,run_id=run_id,source_run="latent_token01",arm="V3D",seed=42,k=3,split="dev",n=1562,
          exact_native=True,files=files,scripts=hashes(),index_sha256=digest(INDEX),
          scores_sha256=digest(out/"scores.npz"))
    gpu = meta["card"]
    check(diag.replay.audit.CARDS[gpu["uuid"]]==gpu["physical_index"] in (3,4),"Unexpected GPU")
    match(meta["environment"],visible_devices_env=gpu["uuid"])
    check(rank.report._environment(meta["environment"])==rank.report._environment(cfg["environment"]),"Environment")
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        a = dict(f)
    for k,v in dict(original,points=POINTS,kinds=KINDS,modes=MODES).items():
        check(np.array_equal(a[k],v),"Archived array changed: "+k)
    lengths,groups,y,ids = (a[k] for k in ("lengths","groups","gold","ids"))
    check(len(lengths)==1562 and int(lengths.sum())==323547 and np.all(lengths>9),"Invalid lengths")
    check(np.array_equal(a["donors"],pairs(lengths,groups,y)),"Donors changed")
    controls(a["scores"],a["v3d"][:,2])
    result = analyze(a)
    result.update(metadata=meta,baselines=SOURCES)
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"report.md").open("x",encoding="utf8") as fp:
        fp.write(render(result))
    with (folder/"predictions.csv").open("x",encoding="utf-8-sig",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["id","group","length","gold","original","t1c","point","kind","mode","donor_id",
                         "donor_group","donor_length","donor_gold","prediction","A","B","C","D"])
        v,c = (a[k][:,2].argmax(1) for k in ("v3d","t1c"))
        for i,j,k in np.ndindex(a["scores"].shape[:3]):
            z = a["scores"][i,j,k]
            pred = z.argmax(1)
            for r,d in enumerate(a["donors"][j]):
                writer.writerow([ids[r],groups[r],lengths[r],"ABCD"[y[r]],"ABCD"[v[r]],"ABCD"[c[r]],
                                 POINTS[i],KINDS[j],MODES[k],ids[d],groups[d],lengths[d],"ABCD"[y[d]],
                                 "ABCD"[pred[r]],*z[r]])
    result["output_sha256"] = {name:digest(folder/name) for name in ("report.md","predictions.csv")}
    rank.write(folder/"summary.json",result)
    print(folder/"report.md")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--source-run",choices=["latent_token01"],default="latent_token01")
    parser.add_argument("--seed",type=int,choices=[42],default=42)
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    out = dt.tr.run_dir(args.run_id,"V3D",42)
    folder = out.parents[1]/"reports/dev42"
    check(args.run_id not in ("reference","t101",args.source_run) and out.resolve()==out and
          folder.resolve()==folder,"Invalid target")
    if args.report:
        check(not folder.exists(),"Report already exists")
        report(args.run_id,out,folder)
    else:
        check(not out.exists(),"Diagnostic already exists")
        run(args.run_id,out)
