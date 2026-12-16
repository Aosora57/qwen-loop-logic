"""Frozen, out-of-distribution dev diagnostics. No bottleneck training or parameter edits."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import time

if __name__=="__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",TOKENIZERS_PARALLELISM="false")
    if "--report" in sys.argv:
        os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import latent_util_dispatch as dispatch
import latent_util_mechanism as mech
from verify_decision import ROOT, INDEX, check, match, read, digest

diag,dt,rank,probe = mech.diag,mech.dt,mech.rank,mech.probe
ARCHIVE = "latent_mechanism01"
SOURCE = "latent_util_train01"
HASHES = {"V3D":"460efcb81c86c45d44bbc257e4ea2c0869f737290b0d397d9047bdecbf1e3e57",
          "V41A":"0f9de92efe87e3cadeec53627476118573272f4fb36fb5eb4e54860770c4ba47"}
# Zero-based layer indices where suffix queries may see the latent block.
ROUTES = dict(strict=(0,28), double=(0,0), after_prefix=(6,28), late=(10,28), early=(0,10))
CONTROLS = ("native","causal","all_out")
KEYS = (*CONTROLS,*ROUTES)


def masks(pos,width):
    start = diag.lm.starts(pos)
    col = torch.arange(width+8,device=pos.device)
    key = col[None,None,None,:]
    suffix_query = col[None,None,:,None] >= (start+8)[:,None,None,None]
    causal = diag.lm.causal_mask(pos,width,8)
    strict = causal & (~suffix_query | (key>=start[:,None,None,None]))
    double = causal & (~suffix_query | (key>=(start+8)[:,None,None,None]))
    check(bool(double.any(-1).all()),"Empty attention row")
    return strict,double


@torch.no_grad()
def forward(net,x,pos,route,*,capture=False,tokens=None):
    """Use the archived MATH wrapper. Switch the explicit mask at a layer boundary only."""
    strict,double = masks(pos,x.shape[1])
    lo,hi = ROUTES[route]
    mask = (strict if lo==0 and hi else double).clone()
    suffix = diag.lm.starts(pos)[:,None]+8+torch.arange(9,device=x.device)
    rows = torch.arange(len(x),device=x.device)[:,None]
    history = []
    def save(module,args,out):
        history.append(out[rows,suffix])
    layers = net.base.model.layers
    with ExitStack() as stack:
        if capture:
            for layer in layers:
                stack.callback(layer.register_forward_hook(save).remove)
        for index,replacement in ((lo,strict),(hi,double)):
            if 0<index<28:
                def switch(module,args,new=replacement):
                    mask.copy_(new)
                stack.callback(layers[index].register_forward_pre_hook(switch).remove)
        with diag.monitor(net,mask):
            logits = net(x,pos,3,mask=mask,tokens=tokens).float()
    return logits,torch.stack(history) if capture else None


@torch.no_grad()
def witness(net,x,pos,roles):
    """Keep positions, suffix and template constant. Replace only the displayed problem text."""
    edit = (roles>=1)&(roles<=3)
    check(bool((edit.sum(1)>0).all()),"Missing problem text")
    altered = x.masked_fill(edit,13)
    check(bool((altered!=x).any(1).all()),"No perturbation")
    result = dict(n=len(x),edited_tokens=int((altered!=x).sum()),calls=len(diag.CALLS))
    for route in ("double","strict"):
        original,hidden = forward(net,x,pos,route,capture=True)
        changed,after = forward(net,altered,pos,route,capture=True)
        check(len(hidden)==36 and torch.isfinite(after).all() and torch.isfinite(hidden).all(),"Invalid witness")
        diff = (after!=hidden).flatten(1).any(1)
        if route=="double":
            check(not diff.any() and torch.equal(original,changed),"Text reached an isolated suffix")
        else:
            # First-layer values come from still input-independent R rows. The next layer
            # can read text-dependent latent states. Do not require an answer flip.
            check(not diff[0] and diff[1:].any() and not torch.equal(original,changed),
                  "No indirect transmission, or an unexpected first-layer path")
        result[route] = dict(changed_suffix_calls=(torch.where(diff)[0]+1).tolist(),
                             changed_scores=int((original!=changed).any(1).sum()),
                             max_abs=float((original-changed).abs().max()),
                             flips=int((original.argmax(1)!=changed.argmax(1)).sum()))
    return result


def inventory(arm):
    args = argparse.Namespace(run_id=ARCHIVE,source_run=SOURCE)
    path,meta,a = mech.checked(args,arm)
    check(digest(path/"summary.json")==HASHES[arm],"Historical mechanism metadata changed")
    ref = meta["source"]
    origin = ROOT/ref["run_id"]/arm/"s42"
    base = {key:a[key] for key in ("ids","groups","gold",*CONTROLS)}
    check(all(np.isfinite(a[k]).all() and a[k].shape==(1562,4) for k in CONTROLS),"Bad archive")
    stamp = dict(source=ref,reference_run=ARCHIVE,reference_sha256=HASHES[arm],
                 mechanism_sha256=meta["files"]["mechanism.npz"],index_sha256=digest(INDEX),
                 code={f:digest(HERE/f) for f in ("latent_bottleneck_replay.py","latent_util_dispatch.py",
                                                  "latent_util_mechanism.py","latent_token_diagnostics.py","latent_probe.py")})
    return origin,base,stamp


@torch.no_grad()
def replay(net,ds,roles,base):
    batches,y,_ = ds
    result = {key:torch.empty(len(y),4,device=y.device) for key in ROUTES}
    with dt.autocast_ctx(y.device):
        x,pos,ix = batches[0]
        # A direct equality witness for historical controls on this host and card.
        for name in CONTROLS:
            mask = None if name=="native" else diag.blocked(name,pos,roles)
            with diag.monitor(net,mask):
                z = net(x,pos,3,mask=mask)
            check(np.array_equal(z.cpu().numpy(),base[name][ix.cpu().numpy()]),"Historical control changed: "+name)
        proof = witness(net,x,pos,roles)
        proof.update(batch=0,indices=ix.tolist(),controls_exact=list(CONTROLS))
        for j,(x,pos,ix) in enumerate(batches):
            for route in ROUTES:
                result[route][ix] = forward(net,x,pos,route)[0]
            if (j+1)%6==0:
                print("batches",j+1,"of",len(batches),flush=True)
    check(all(torch.isfinite(z).all() for z in result.values()),"Nonfinite dev scores")
    return dict(base,**{k:z.cpu().numpy() for k,z in result.items()}),proof


def run(run_id,arm,out):
    gpu = dispatch.card()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    device = torch.device("cuda")
    check(torch.cuda.device_count()==1 and gpu["physical_index"] in (4,5,6,7),"Use one authorized GPU")
    origin,base,stamp = inventory(arm)
    cfg,ev = read(origin/"config.json"),read(origin/"eval_dev.json")
    program = dispatch.train if arm=="V41A" else dispatch.train.base
    info = program.provenance(device,program.ARMS[arm])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,backbone = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    model = dispatch.train.UtilModel if arm=="V41A" else diag.lm.LatentModel
    net = dt.reload_model(model(backbone,arm,42).to(device),origin/"best.pt").requires_grad_(False)
    check(net.base.config._attn_implementation=="sdpa","Unexpected attention implementation")
    match(ev["tokens"],sha256=dispatch.train.tensor_sha(net.reasoning_tokens))
    if arm=="V41A":
        match(ev,classifier_sha256=dispatch.train.hashes(net))
    rows = diag.replay.dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    diag.lm.validate_batches(ds)
    check(len(ds[0])==36 and ds[2]==323547 and sum(x.numel() for x,_,_ in ds[0])==328887,"Batch drift")
    x,pos,ix = ds[0][0]
    roles = diag.replay.role_batches([rows[i] for i in ix.tolist()],tok,[(x,pos,torch.arange(len(x)))])[0][0]
    dt.sync(device,reset=True)
    started = time.perf_counter()
    data,proof = replay(net,ds,roles,base)
    dt.sync(device)
    elapsed = time.perf_counter()-started
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**data)
    rank.write(out/"summary.json",dict(**stamp,run_id=run_id,arm=arm,seed=42,k=3,split="dev",n=len(rows),
               card=gpu,environment=info["environment"],proof=proof,seconds=elapsed,peak_gib=dt.peak(device),
               routes={k:list(v) for k,v in ROUTES.items()},backend="MATH",calls=list(diag.CALLS),
               scores_sha256=digest(out/"scores.npz")))
    print(out/"scores.npz",proof,flush=True)


def load(run_id,arm):
    out = dt.tr.run_dir(run_id,arm,42)
    check(out.resolve()==out,"Unsafe input path")
    origin,base,stamp = inventory(arm)
    meta = read(out/"summary.json")
    match(meta,**stamp,run_id=run_id,arm=arm,seed=42,k=3,split="dev",n=1562,backend="MATH",
          calls=list(diag.CALLS),routes={k:list(v) for k,v in ROUTES.items()},scores_sha256=digest(out/"scores.npz"))
    gpu = meta["card"]
    check(gpu["physical_index"] in (4,5,6,7),"Unexpected run card")
    match(meta["environment"],visible_devices_env=gpu["uuid"])
    cfg = read(origin/"config.json")
    check(rank.report._environment(meta["environment"])==rank.report._environment(cfg["environment"]),
          "Runtime drift")
    proof = meta["proof"]
    match(proof,batch=0,calls=36,controls_exact=list(CONTROLS))
    match(proof["double"],changed_suffix_calls=[],changed_scores=0,max_abs=0.,flips=0)
    check(proof["strict"]["changed_scores"]>0 and min(proof["strict"]["changed_suffix_calls"])>1,
          "Invalid isolation witness")
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for key,expected in base.items():
        check(np.array_equal(data[key],expected),"Mismatched control "+key)
    check(all(data[key].shape==(1562,4) and data[key].dtype==np.float32 and
              np.isfinite(data[key]).all() for key in ROUTES),"Invalid scores")
    return data,meta


def analyze(samples):
    y,groups = samples["V3D"]["gold"],samples["V3D"]["groups"]
    values,requests,interactions = {},[],{}
    for arm,data in samples.items():
        check(all(np.array_equal(data[k],samples["V3D"][k]) for k in ("gold","ids","groups")),"Unpaired dev data")
        for k in KEYS:
            values[arm+"/"+k] = data[k]
        for key in KEYS:
            for ref in ("native","causal","double"):
                if key!=ref and key!="native" and not (key=="causal" and ref=="double"):
                    requests.append((arm+"/"+key,arm+"/"+ref))
        requests.extend([(arm+"/late",arm+"/early"),(arm+"/strict",arm+"/late"),
                         (arm+"/strict",arm+"/after_prefix")])
    for key in KEYS:
        requests.append(("V41A/"+key,"V3D/"+key))
    for key,ref in (("strict","causal"),("strict","double"),("late","double"),("early","double"),
                    ("late","early"),("all_out","causal")):
        interactions[key+"-"+ref] = ("V41A/"+key,"V41A/"+ref,"V3D/"+key,"V3D/"+ref)
    hit = {k:z.argmax(1)==y for k,z in values.items()}
    paired = probe.compare(values,y,groups,requests)
    def logp(z):
        h = z.astype(np.float64)-z.max(1,keepdims=True)
        return h-np.log(np.exp(h).sum(1,keepdims=True))
    for r in paired:
        before,after = logp(values[r["right"]]),logp(values[r["left"]])
        r.update(kl=float((np.exp(before)*(before-after)).sum(1).mean()),
                 tv=float(.5*np.abs(np.exp(before)-np.exp(after)).sum(1).mean()))
    return dict(metrics=probe.statistics(values,y),paired=paired,interaction=mech.difference(hit,groups,interactions))


def render(s):
    lines = ["# V4-3/4 · 冻结瓶颈可行性回放","",
             "两组均为开发集 K3，种子 42，固定已选权重。没有渐进屏蔽训练或严格瓶颈训练。"
             "冻结时改变可见性会产生分布外扰动，结果不能替代匹配训练，也不能单独证明推理分工。","",
             "native 为原生因果，causal 为显式因果，all_out 只禁止后缀读取隐式行。"
             "三者来自 latent_mechanism01，当前卡第一批逐值核对。除 native 外均使用同形布尔掩码和 SDPA MATH。","",
             "以下五种方式在全部 36 次调用中均禁止九个模板后缀位置直接读取原文和指令。"
             "后缀始终可读取自身因果历史。题面和八个隐式位置保持原有因果可见性。"
             "保留位置编号和长度，double 仍可能含长度、模板等线索。","",
             "|方式|允许后缀读取隐式行的零基层号|调用次数|","|---|---|---|"]
    for k,(lo,hi) in ROUTES.items():
        label = f"{lo}–{hi-1}" if hi else "无"
        lines.append(f"|{k}|{label}|{sum(lo<=i<hi for i in diag.CALLS)}|")
    lines += ["","## 固定首批验证","","把题干、问题和选项对应 token 换成句点 ID 13，保留位置及模板。"
              "逐次检查整段后缀。double 所有后缀状态及答案分数逐值不变。"
              "strict 首层后缀未变，后续出现变化。该验证只说明存在间接通路。",""]
    for arm,meta in s["metadata"].items():
        p = meta["proof"]
        lines.append(f"- {arm} 卡 {meta['card']['physical_index']}，首批 {p['n']} 题。strict "
                     f"{p['strict']['changed_scores']} 题分数变化，换答 {p['strict']['flips']} 题。"
                     f"全部新回放含检查 {meta['seconds']:.2f} 秒，峰值 {meta['peak_gib']:.3f} GiB。")
    lines += ["","## K3 表现","","|组与路径|正确|准确率%|Top2%|NLL|Brier|ECE10%|","|"+"---|"*7]
    for key,m in s["metrics"].items():
        lines.append(f"|{key}|{m['correct']}|{100*m['top1']:.3f}|{100*m['top2']:.3f}|"
                     f"{m['nll']:.5f}|{m['brier']:.5f}|{100*m['ece10']:.3f}|")
    lines += ["","## 配对差","","左侧减右侧。改对、改错及 KL（nat）从右侧参照到左侧。"
              "错误集按题号计算 Jaccard。准确率差按题干同步重抽 10,000 次（62194）。"
              "未校正多重比较和开发集选轮，区间不含训练随机性。","","|比较|差pp|95%区间|改对|改错|换答|KL|总变差|错误Jaccard|",
              "|"+"---|"*9]
    for r in s["paired"]:
        jac = r["error_jaccard"]
        lines.append(f"|{r['left']} − {r['right']}|{r['delta_pp']:+.4f}|{r['ci95']}|{r['fixed']}|"
                     f"{r['spoiled']}|{r['changed']}|{r['kl']:.6g}|{r['tv']:.6g}|{round(jac,5) if jac is not None else '—'}|")
    lines += ["","## 路径效应差","","各自左侧路径减右侧路径，再取 V41A 减 V3D。","",
              "|效应|净增差|差pp|95%区间|","|---|---|---|---|"]
    for k,r in s["interaction"].items():
        lines.append(f"|{k}|{r['net']:+d}|{r['delta_pp']:+.4f}|{r['ci95']}|")
    return "\n".join(lines)+"\n"


def report(run_id,folder):
    records = {arm:load(run_id,arm) for arm in mech.ARMS}
    meta = {arm:r[1] for arm,r in records.items()}
    check(meta["V3D"]["proof"]["indices"]==meta["V41A"]["proof"]["indices"],"Different witness batches")
    result = analyze({arm:r[0] for arm,r in records.items()})
    result.update(metadata=meta)
    print(probe.publish(folder,result,render(result),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_route01")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm",choices=mech.ARMS)
    mode.add_argument("--report",action="store_true")
    args = p.parse_args()
    out = dt.tr.run_dir(args.run_id,args.arm or "V3D",42)
    folder = out.parents[1]/"reports/dev42"
    check(args.run_id not in (ARCHIVE,SOURCE,"latent_token01","reference") and
          out.resolve()==out and folder.resolve()==folder and not folder.exists(),"Unsafe or existing destination")
    if args.report:
        report(args.run_id,folder)
    else:
        check(not out.exists(),"Replay already exists")
        run(args.run_id,args.arm,out)
