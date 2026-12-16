"""V4-1A versus frozen V3-D. Measure hidden gradients, rank, causal edges and linear decoding."""
import argparse
import math
import os
from pathlib import Path
import sys
import time

if __name__=="__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",TOKENIZERS_PARALLELISM="false")
    if "--probe" in sys.argv or "--report" in sys.argv:
        os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import latent_features as features, latent_util_train as train
from attention import latent_probe as probe
import latent_token_diagnostics as diag
from verify_decision import ROOT,INDEX,check,digest,read,match

dt,rank = features.dt,diag.rank
ARMS = ("V3D","V41A")
REGIONS = ("text","text8","latent","suffix","answer")
BATCHES = tuple(range(0,267,38))
LIMIT = 2350
MASKS = ("native","causal","all_out")


def regions(pos,width):
    p = features.starts(pos)[:,None]
    col = torch.arange(width,device=pos.device)[None]
    end = pos[:,-1:]+8
    prior = col<p
    return torch.stack((prior,prior&(col>=p-8),(col>=p)&(col<p+8),
                        (col>=p+8)&(col<=end),col==end))


def micro(net,x,pos,y,k,n):
    """Run the original endpoint with frozen weights and make just the input activation a leaf."""
    check(not net.training and not any(p.requires_grad for p in net.parameters()),"Expected frozen model")
    hidden = {}
    def observer(event,step,h):
        if event=="embed":
            h.requires_grad_(True)
        name = event+str(step) if event=="step" else ("post" if event=="suffix" else event)
        hidden[name] = h
    aux = net.arm=="V41A" and k==3
    with dt.autocast_ctx(x.device):
        if aux:
            logits,extra = net(x,pos,k,observer=observer,return_aux=True)
        else:
            logits = net(x,pos,k,observer=observer)
        losses = {"main":train.base.transfer.loss(logits,y).sum()/n}
        if aux:
            losses["aux"] = F.cross_entropy(extra,y,reduction="sum")/n
    masks = regions(pos,x.shape[1]+8)
    outputs = {}
    for kind,objective in losses.items():
        names = [key for key in hidden if kind=="main" or key!="post"]
        grads = torch.autograd.grad(objective,[hidden[key] for key in names],retain_graph=aux and kind=="main")
        energy = torch.stack([g.float().square().sum(-1) for g in grads])
        summed = torch.stack([energy.masked_fill(~m,0).double().sum((1,2)) for m in masks],dim=1)
        outputs[kind] = (names,objective.detach(),summed)
    return masks.sum((1,2)),outputs


def gradient_batch(net,batch,y,k,limit=LIMIT):
    x,pos,ix = batch
    check(k in (1,3) and bool((features.starts(pos)>=8).all()),"Unexpected input or budget")
    size = max(1,limit//x.shape[1])
    totals = {}
    counts = torch.zeros(len(REGIONS),device=x.device,dtype=torch.long)
    for start in range(0,len(x),size):
        sl = slice(start,start+size)
        count,parts = micro(net,x[sl],pos[sl],y[ix[sl]],k,len(ix))
        counts += count
        for kind,(names,loss,energy) in parts.items():
            if kind not in totals:
                totals[kind] = (names,loss.double(),energy)
            else:
                keys,before,values = totals[kind]
                check(keys==names,"Stage drift")
                totals[kind] = (keys,before+loss,values+energy)
    result = {}
    for key,(names,loss,energy) in totals.items():
        check(math.isfinite(float(loss)) and bool(torch.isfinite(energy).all()),"Nonfinite hidden gradients")
        result[f"K{k}_{key}"] = dict(loss=float(loss),weight=.1 if key=="aux" else .5,
             energy={event:dict(zip(REGIONS,values,strict=True)) for event,values in zip(names,energy.tolist(),strict=True)})
    return dict(zip(REGIONS,counts.tolist(),strict=True)), result


def gradients(net,ds,rows):
    batches,y,_ = ds
    before = [(id(p),p._version) for p in net.parameters()]
    records = []
    for i in BATCHES:
        batch = batches[i]
        ix = batch[2].tolist()
        n,scores = gradient_batch(net,batch,y,1)
        n3,deep = gradient_batch(net,batch,y,3)
        check(n==n3 and n["text8"]==n["latent"]==len(ix)*8,"Unmatched regions")
        records.append(dict(batch=i,row_indices=ix,ids=[str(rows[j]["example_id"]) for j in ix],
                            width=batch[0].shape[1],counts=n,losses=dict(scores,**deep)))
        print("gradient batch",i,flush=True)
    check(before==[(id(p),p._version) for p in net.parameters()] and all(p.grad is None for p in net.parameters()),
          "Unexpected parameter update")
    return records


def grad_stats(records):
    result = {}
    for key,example in records[0]["losses"].items():
        stages = {}
        for stage in example["energy"]:
            group = {}
            for name in REGIONS:
                norms = [math.sqrt(r["losses"][key]["energy"][stage][name]/r["counts"][name]) for r in records]
                avg = float(np.mean(norms))
                group[name] = dict(rms=avg,weighted=example["weight"]*avg,batches=norms)
            stages[stage] = group
        result[key] = stages
    return result


def effective_rank(states):
    """Per-item entropy rank, in [1,8] for nonzero matrices. Also return the fraction of 8."""
    h = np.asarray(states,dtype=np.float64)
    check(h.ndim==3 and h.shape[1]==8 and np.isfinite(h).all(),"Expected eight finite rows")
    gram = h@h.transpose(0,2,1)
    singular = np.sqrt(np.maximum(np.linalg.eigvalsh(gram),0.))
    total = singular.sum(1,keepdims=True)
    p = singular/np.maximum(total,1e-30)
    value = np.exp(-(p*np.log(np.maximum(p,1e-30))).sum(1))
    value[total[:,0]==0] = 0.
    return value,value/8


@torch.no_grad()
def dev_forward(net,ds,ref,extra=None):
    """Exact native replay and a same-shape, same-math-kernel pair for all suffix positions."""
    bs,y,_ = ds
    z = {name:torch.empty((len(y),4),device=y.device) for name in MASKS}
    ranks = torch.empty((len(y),len(diag.STAGES)),dtype=torch.float64)
    check((net.arm=="V41A")== (extra is not None),"Unexpected auxiliary model")
    for x,pos,ix in bs:
        loc = (torch.arange(len(x),device=x.device)[:,None],
               features.starts(pos)[:,None]+torch.arange(8,device=x.device))
        states = {}
        def observer(event,step,h):
            states[event+str(step) if event=="step" else event] = h[loc]
        with dt.autocast_ctx(y.device):
            z["native"][ix] = net(x,pos,3,observer=observer)
            if extra is not None:
                for k in (1,2,3):
                    main,aux = net(x,pos,k,return_aux=True)
                    check(torch.equal(main.cpu(),ref[ix.cpu(),k-1]) and torch.equal(aux.cpu(),extra[ix.cpu(),k-1]),
                          "Auxiliary replay mismatch")
            for name in MASKS[1:]:
                mask = diag.blocked(name,pos,torch.zeros_like(x))
                with diag.monitor(net,mask):
                    z[name][ix] = net(x,pos,3,mask=mask)
                if name=="all_out":
                    with diag.monitor(net,mask):
                        control = net(x,pos,3,mask=mask,tokens=torch.zeros_like(net.reasoning_tokens))
                    check(torch.equal(control,z[name][ix]),"Blocked rows still affect output")
        check(tuple(states)==diag.STAGES,"Unexpected observation stages")
        h = torch.stack(list(states.values()),1).float().cpu().numpy()
        raw,_ = effective_rank(h.reshape(-1,8,h.shape[-1]))
        ranks[ix.cpu()] = torch.from_numpy(raw.reshape(len(x),-1))
    check(torch.equal(z["native"].cpu(),ref[:,2]),"Native K3 mismatch")
    return dict(**{key:t.cpu().numpy() for key,t in z.items()},rank=ranks.numpy(),rank_fraction=ranks.numpy()/8)


def script_hashes():
    return dict(diag.scripts(),**{name:digest(HERE/name) for name in
                ("latent_util_mechanism.py","latent_features.py","latent_probe.py")})


def source(arm,source_run):
    name = "latent_token01" if arm=="V3D" else source_run
    index = dt.index_rows("dev")
    path = dt.tr.run_dir(name,arm,42)
    check(path.resolve()==path,"Unsafe source")
    cfg,t,ev = [read(path/f) for f in ("config.json","train.json","eval_dev.json")]
    spec = diag.lm.ARMS[arm] if arm=="V3D" else train.ARMS[arm]
    names = ["config.json","train.json","eval_dev.json","dev.npz","candidates.npz","initial.npz","best.pt"]
    if arm=="V41A":
        names.append("aux_dev.npz")
    files = {f:digest(path/f) for f in names}
    for obj in (cfg,t,ev):
        match(obj,run_id=name,arm=arm,seed=42,deterministic=True,new_params=8192+(4100 if arm=="V41A" else 0))
    match(cfg,arm_spec=spec,**spec,smoke=False,short=False,mode="causal",gate_path="P0")
    match(cfg["hyperparameters"],micro_scale=1.,microbatch_token_budget=LIMIT,schedule_steps=801)
    for obj in (t,ev):
        match(obj,checkpoint_sha256=files["best.pt"],config_sha256=files["config.json"],
              candidates_sha256=files["candidates.npz"])
    match(ev,split="dev",n=len(index),budgets=[1,2,3],exact_selected=True,eval_index_sha256=digest(INDEX),
          train_sha256=files["train.json"],dev_sha256=files["dev.npz"],initial_sha256=files["initial.npz"],
          source_sha256=cfg["source_sha256"],model_sha256=cfg["model_sha256"],precision=cfg["precision"])
    match(t,selection_k=3,updates=801,smoke=False,short=False)
    check(len(t["history"])==3,"Missing epochs")
    best = max(range(3),key=lambda i:(t["history"][i]["dev"]["correct"],-t["history"][i]["dev"]["nll"]))
    match(t,chosen=best+1,chosen_step=267*(best+1))
    for key,sha in cfg["source_sha256"].items():
        check(digest(dt.tr.ROOT/key)==sha,"Changed backbone source "+key)
    ref = dict(run_id=name,arm=arm,seed=42,chosen=best+1,sha256=files,source_sha256=cfg["source_sha256"])
    expected = features.archived(ref)
    with np.load(path/"candidates.npz",allow_pickle=False) as f:
        check(np.array_equal(f["logits"][:,best],expected[:,2].numpy()) and
              np.array_equal(f["ids"],[x["example_id"] for x in index]) and
              np.array_equal(f["gold"],[x["answer"] for x in index]),"Candidate mismatch")
    extra = None
    if arm=="V41A":
        match(ev,aux_dev_sha256=files["aux_dev.npz"])
        with np.load(path/"aux_dev.npz",allow_pickle=False) as f:
            dt.validate_score_arrays(f["ids"],f["gold"],f["logits"],index,[1,2,3])
            extra = torch.from_numpy(f["logits"])
    return ref,cfg,ev,expected,extra


def destination(run_id,arm,source_run):
    return features.folder(run_id,arm,{a:("latent_token01" if a=="V3D" else source_run,a) for a in ARMS})


def run(args):
    arm = args.arm
    folder = destination(args.run_id,arm,args.source_run)
    check(not folder.exists() and args.run_id!=args.probe_run,"Existing or unsafe run")
    gpu = train.base.card()
    device = diag.replay.setup(42)
    ref,cfg,ev,expected,extra = source(arm,args.source_run)
    prog = train if arm=="V41A" else train.base
    info = prog.provenance(device,prog.ARMS[arm])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,base = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = train.UtilModel(base,arm,42) if arm=="V41A" else diag.lm.LatentModel(base,arm,42)
    path = ROOT/ref["run_id"]/arm/"s42"/"best.pt"
    dt.reload_model(net.to(device),path).requires_grad_(False)
    check(net.base.config._attn_implementation=="sdpa","Need native attention")
    match(ev["tokens"],sha256=train.tensor_sha(net.reasoning_tokens))
    if extra is not None:
        match(ev,classifier_sha256=train.hashes(net))
    training,dev,_ = dt.tr.load_chinese_splits()
    files,stats = {},{}
    for split,rows in (("dev",dev),("train",training)):
        ds = dt.make_batches(rows,tok,device)
        features.validate_batches(ds)
        check((len(ds[0]),ds[2],sum(x.numel() for x,_,_ in ds[0]))==features.BATCHES[split],"Batch drift")
        dt.sync(device,reset=True)
        started = time.perf_counter()
        fixes = None
        if arm=="V41A" or split=="dev":
            ends,fixes = features.corrected(rows,tok,ds[0])
            data = features.collect(net,arm,ds,rows,split,ends,expected if split=="dev" else None)
        if split=="dev":
            arrays = dev_forward(net,ds,expected,extra)
            arrays.update(ids=np.asarray(data["ids"]),gold=data["gold"].numpy(),groups=data["stem_group"].numpy())
            if extra is not None:
                arrays["aux"] = extra.numpy()
            folder.mkdir(parents=True,exist_ok=False)
            with (folder/"mechanism.npz").open("xb") as fp:
                np.savez_compressed(fp,**arrays)
            files["mechanism.npz"] = digest(folder/"mechanism.npz")
        else:
            records = gradients(net,ds,rows)
        if arm=="V41A":
            file = folder/f"{split}.pt"
            with file.open("xb") as fp:
                torch.save(data,fp)
            files[file.name] = digest(file)
        if arm=="V41A" or split=="dev":
            del data
        dt.sync(device)
        stats[split] = dict(seconds=time.perf_counter()-started,peak_gib=dt.peak(device),endpoint_fixes=fixes)
        print(arm,split,stats[split],flush=True)
        del ds
    check(digest(path)==ref["sha256"]["best.pt"],"Changed checkpoint")
    rank.write(folder/"summary.json",dict(run_id=args.run_id,arm=arm,seed=42,source=ref,card=gpu,
               environment=info["environment"],files=files,stats=stats,script_sha256=digest(Path(__file__)),
               scripts=script_hashes(),exact_dev=True,index_sha256=digest(INDEX),stages=list(diag.STAGES),
               batches=records,gradient=grad_stats(records),kernel="MATH",blocked_zero_exact=True))
    print(folder,flush=True)


def checked(args,arm):
    folder = destination(args.run_id,arm,args.source_run)
    meta = read(folder/"summary.json")
    ref,cfg,_,expected,extra = source(arm,args.source_run)
    match(meta,run_id=args.run_id,arm=arm,seed=42,source=ref,script_sha256=digest(Path(__file__)),
          scripts=script_hashes(),exact_dev=True,index_sha256=digest(INDEX),stages=list(diag.STAGES),
          kernel="MATH",blocked_zero_exact=True)
    gpu = meta["card"]
    check(diag.replay.audit.CARDS.get(gpu["uuid"])==gpu["physical_index"] in (3,4),"Unexpected hardware")
    match(meta["environment"],visible_devices_env=gpu["uuid"])
    check(rank.report._environment(meta["environment"])==rank.report._environment(cfg["environment"]),
          "Hardware or environment changed")
    for name in (["mechanism.npz","train.pt","dev.pt"] if arm=="V41A" else ["mechanism.npz"]):
        check(digest(folder/name)==meta["files"][name],"Changed file "+name)
    with np.load(folder/"mechanism.npz",allow_pickle=False) as f:
        a = dict(f)
    index = dt.index_rows("dev")
    for key,field in (("ids","example_id"),("gold","answer"),("groups","stem_group")):
        check(np.array_equal(a[key],[r[field] for r in index]),"Dev mismatch "+key)
    check(np.array_equal(a["native"],expected[:,2].numpy()) and
          (extra is None or np.array_equal(a["aux"],extra.numpy())),"Changed scores")
    check(a["rank"].shape==(len(index),6) and (a["rank"]>0).all() and (a["rank"]<=8.000001).all()
          and np.array_equal(a["rank"]/8,a["rank_fraction"]),"Bad ranks")
    check([x["batch"] for x in meta["batches"]]==list(BATCHES) and
          grad_stats(meta["batches"])==meta["gradient"],"Changed gradient records")
    return folder,meta,a


def fit_probe(args):
    torch.set_num_threads(args.threads)
    arm = "V41A"
    folder,_,_ = checked(args,arm)
    out = folder/"probe"
    check(not out.exists(),"Existing probes")
    def loader(run_id,key,split):
        return features.load_features(run_id,key,split,sources={arm:(args.source_run,arm)},
                                      extractor_sha256=digest(Path(__file__)))
    summary,files = probe.analyze(args.run_id,arm,folder,loader)
    print(probe.publish(out,summary,probe.render(summary),files))


def read_probe(folder,run_id,arm,ref,axes):
    src = folder/"probe"
    s = read(src/"summary.json")
    match(s,arm=arm,run_id=run_id,protocol=probe.protocol(),feature_summary_sha256=digest(folder/"summary.json"),
          stages=features.stages("D"),train_n=12126,dev_n=1562,dev_groups=1546)
    match(s["source"],run_id=ref["run_id"],arm=ref["arm"],seed=42,chosen=ref["chosen"])
    for f in ("config.json","best.pt","dev.npz"):
        match(s["source"]["sha256"],**{f:ref["sha256"][f]})
    for f in ("report.md","partition.npz","predictions.npz"):
        check(digest(src/f)==s["files"][f],"Changed probe file")
    match(s,feature_files=read(folder/"summary.json")["files"])
    with np.load(src/"partition.npz",allow_pickle=False) as tr,np.load(src/"predictions.npz",allow_pickle=False) as dev:
        val,perm = probe.partition(tr["stem_group"])
        check(np.array_equal(tr["inner_validation"],val) and np.array_equal(tr["negative_source"],perm),
              "Probe partition drift")
        for label,data,keys in (("train",tr,tr.files),("dev",dev,("ids","gold","row","stem_group"))):
            for key in keys:
                value = data[key]
                check(np.array_equal(axes.setdefault((label,key),value),value),"Unpaired probes")
        names,z = dev["names"].tolist(),dev["scores"]
        check(len(set(names))==len(names)==z.shape[1] and z.shape==(1562,len(names),4)
              and np.array_equal(dev["pred"],z.argmax(2)) and np.isfinite(z).all(),"Probe values")
        values = {name:z[:,i] for i,name in enumerate(names)}
        for name,v in values.items():
            match(s["metrics"][name],correct=int((v.argmax(1)==dev["gold"]).sum()))
    return values,dict(sha256=digest(src/"summary.json"),projection=s["projection_sha256"])


def difference(hits,groups,formulas):
    changes = []
    for key,(a,b,c,d) in formulas.items():
        diff = (hits[a].astype(int)-hits[b])-(hits[c].astype(int)-hits[d])
        changes.append(diff)
    return {key:dict(net=int(v.sum()),delta_pp=float(100*v.mean()),ci95=ci)
            for key,v,ci in zip(formulas,changes,probe.intervals(changes,groups),strict=True)}


def contrasts(samples,probes):
    a = samples["V3D"]
    y,groups = a["gold"],a["groups"]
    values,comparisons,interactions,ranks = {},[],{},{}
    for arm in ARMS:
        data = samples[arm]
        check(all(np.array_equal(a[k],data[k]) for k in ("ids","gold","groups")),"Unpaired interventions")
        check(np.array_equal(data["native"],probes[arm]["LM/K3"]),"Probe baseline differs")
        ranks[arm] = {key:dict(rank=float(data["rank"][:,i].mean()),fraction=float(data["rank_fraction"][:,i].mean()))
                      for i,key in enumerate(diag.STAGES)}
        for key in MASKS:
            values[arm+"/"+key] = data[key]
        comparisons.extend([(arm+"/causal",arm+"/native"),(arm+"/all_out",arm+"/causal")])
        for stage in ("step3","post"):
            p = arm+"/"+stage+"/"
            for col in ("latent","latent8","concat","options","answer","answer+text","answer+answer",probe.JOINT):
                values[p+col] = probes[arm][stage+"/"+col]
            comparisons.extend((p+probe.JOINT,p+ref) for ref in ("answer","answer+text","answer+answer"))
    for key in MASKS:
        comparisons.append(("V41A/"+key,"V3D/"+key))
    interactions["block"] = ("V41A/all_out","V41A/causal","V3D/all_out","V3D/causal")
    for stage in ("step3","post"):
        p,q = "V41A/"+stage+"/","V3D/"+stage+"/"
        comparisons.extend((p+k,q+k) for k in ("latent","latent8","concat","options","answer","answer+text",probe.JOINT))
        for k in ("answer","answer+text","answer+answer"):
            interactions[stage+"/"+k] = (p+probe.JOINT,p+k,q+probe.JOINT,q+k)
    hits = {key:z.argmax(1)==y for key,z in values.items()}
    effects = {}
    for arm,data in samples.items():
        x,z = data["causal"],data["all_out"]
        p,q = diag.distribution(x),diag.distribution(z)
        effects[arm] = dict(kl=float((p*(np.log(p)-np.log(q))).sum(1).mean()),
                            tv=float(np.abs(p-q).sum(1).mean()/2),logit_mean_abs=float(np.abs(z-x).mean()),
                            gold_p_delta=float((q-p)[np.arange(len(y)),y].mean()))
    return dict(ranks=ranks,metrics=probe.statistics(values,y),pairs=probe.compare(values,y,groups,comparisons),
                interaction=difference(hits,groups,interactions),block_effect=effects)


def render(s):
    lines = ["# V4-1A · 辅助监督前后的隐式位置", "",
             "V3D 和 V41A 均为种子 42 的选中权重，原始三预算逐值复现。开发集 1,562 题。"+probe.NOTE,"",
             "## 隐藏状态梯度","",
             "固定原训练批 0、38、76、114、152、190、228、266，长度排序后、训练重排前取样，原宽度上限 2,350 token。"
             "冻结参数，用实际末次选中权重在 eval 模式独立对隐藏状态反传。主损失为 CE + 0.5 Brier，"
             "辅助 CE 只用于 V41A 的 K3。本表先对原批平均损失求梯度，逐行求 L2，在各区域内求均方根，再对八批等权平均。"
             "原始梯度未加权，末两列单独乘训练系数 0.5 或 0.1。此为分项幅度，不能直接相加还原联合梯度。","",
             "text 包含隐式区之前的全部有效位置，text8 为末八行。suffix 包含九行模板及答案末位。"
             "各区存在包含关系。post 为末层归一化前，此时主任务只读答案位。辅助头在循环出口，post 无对应梯度。","",
             "|模型|损失|阶段|text|text8|隐式八行|suffix|答案位|加权text8|加权隐式|","|"+"---|"*10]
    for arm in ARMS:
        for key,rows in s["gradients"][arm].items():
            for stage,r in rows.items():
                values = [r[k]["rms"] for k in REGIONS]+[r[k]["weighted"] for k in ("text8","latent")]
                lines.append(f"|{arm}|{key}|{stage}|"+ "|".join(f"{x:.6g}" for x in values)+"|")
    lines += ["","## K3 全开发集有效秩","",
              "每题八行隐式状态不中心化，以奇异值占比的熵取指数，再除以最大秩 8。"
              "报告逐题均值。embed 是输入，prefix 为第 5 层后，step 为阻尼写回后，suffix 为第 27 层后。","",
              "|组|阶段|有效秩|有效秩/8|","|---|---|---|---|"]
    for arm,rows in s["ranks"].items():
        for stage,r in rows.items():
            lines.append(f"|{arm}|{stage}|{r['rank']:.5f}|{r['fraction']:.5f}|")
    lines += ["","## K3 后缀阻断与线性解码","",
              "causal 与 all_out 均为原批形状的显式布尔掩码，使用 SDPA MATH。"
              "all_out 在全部 36 次调用中阻断整个后缀读取八行隐式位置。置零后复算，阻断结果逐值相同。"
              "causal 与 native 差异表示实现路径带来的漂移。注意翻转不等于净损失。","",
              "|模型|KL(因果到阻断)|概率总变差|平均绝对logit差|真值概率差|","|---|---|---|---|---|"]
    for arm,v in s["block_effect"].items():
        lines.append(f"|{arm}|{v['kl']:.6g}|{v['tv']:.6g}|{v['logit_mean_abs']:.6g}|{v['gold_p_delta']:+.6g}|")
    lines += ["","全套 V41A 探针见 V41A/s42/probe。表中 answer+latent 为答案位拼接隐式均值，"
              "answer+text 为答案位拼接四个选项末位均值。V3D 直接复用已核验的 D 探针，同一训练题干分割和开发题序。"
              "岭分数未经温度调整，NLL 和 Brier 不宜与原生头直接比较。","",
              "|模型/读出|正确|准确率%|NLL|Brier|","|---|---|---|---|---|"]
    for key,m in s["metrics"].items():
        lines.append(f"|{key}|{m['correct']}|{100*m['top1']:.4f}|{m['nll']:.5f}|{m['brier']:.5f}|")
    lines += ["","## 差中之差","",
              "block 为阻断减显式因果，其他为联合隐式探针减所列参照。各项再取 V41A 减 V3D，"
              "所有端点按同一题干同步重抽。阻断差值更负表示净损失增大。","",
              "|效应|净增差|差pp|95%区间|","|---|---|---|---|"]
    for key,r in s["interaction"].items():
        lines.append(f"|{key}|{r['net']:+d}|{r['delta_pp']:+.4f}|{r['ci95']}|")
    lines += ["","## 逐项配对","",*probe.table(s["pairs"])]
    return "\n".join(lines)+"\n"


def report(args):
    out = ROOT/args.run_id/"reports/dev42"
    check(out.resolve()==out and not out.exists(),"Unsafe or existing report")
    probes,samples,metadata,axes = {},{},{},{}
    for arm in ARMS:
        folder,meta,a = checked(args,arm)
        key = "D" if arm=="V3D" else arm
        run_id = args.probe_run if key=="D" else args.run_id
        location = features.folder(run_id,key) if key=="D" else folder
        probes[arm],ref = read_probe(location,run_id,key,meta["source"],axes)
        samples[arm] = a
        metadata[arm] = dict(summary_sha256=digest(folder/"summary.json"),probe=ref,**meta)
    for k,f in (("ids","ids"),("gold","gold"),("groups","stem_group")):
        check(np.array_equal(samples["V3D"][k],axes["dev",f]),"Unpaired features "+k)
    check(metadata["V3D"]["probe"]["projection"]==metadata["V41A"]["probe"]["projection"],"Projection changed")
    for old,new in zip(metadata["V3D"]["batches"],metadata["V41A"]["batches"],strict=True):
        match(new,**{k:old[k] for k in ("row_indices","ids","width","counts","batch")})
        check(np.array_equal(axes["train","ids"][old["row_indices"]],old["ids"]),"Gradient batch mismatch")
    result = contrasts(samples,probes)
    result.update(metadata=metadata,gradients={key:m["gradient"] for key,m in metadata.items()})
    print(probe.publish(out,result,render(result),{}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="latent_mechanism01")
    parser.add_argument("--source-run",default="latent_util_train01")
    parser.add_argument("--probe-run",default="latent_utilization01")
    parser.add_argument("--seed",type=int,choices=[42],default=42)
    parser.add_argument("--threads",type=int,choices=range(1,65),default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm",choices=ARMS)
    mode.add_argument("--probe",action="store_true")
    mode.add_argument("--report",action="store_true")
    args = parser.parse_args()
    check(args.run_id not in (args.probe_run,args.source_run,"reference","latent_token01"),"Use an independent run")
    if args.probe:
        fit_probe(args)
    elif args.report:
        report(args)
    else:
        run(args)
