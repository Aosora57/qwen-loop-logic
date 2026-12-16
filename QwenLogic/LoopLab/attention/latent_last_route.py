"""Frozen V42B K3 dev replay. Alter only the R8 query's allowed keys."""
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
import latent_token_diagnostics as diag
import latent_util_report as audit
import latent_probe as probe
from verify_decision import ROOT, INDEX, check, read, digest, match

dt,rank = diag.dt,diag.rank
SOURCE = "latent_util_train01"
ARM = "V42B"
ROUTES = ("native","causal","no_peers","no_text","self_only","drop_early","drop_late")


def mask_for(pos,width,route):
    check(route in ROUTES,"Unknown route")
    if route=="native":
        return None
    mask = diag.lm.causal_mask(pos,width,8)
    start = diag.lm.starts(pos)
    col = torch.arange(width+8,device=pos.device)[None]
    r8 = start+7
    allowed = col==r8[:,None]
    if route in ("causal","no_peers","drop_early","drop_late"):
        allowed |= col<start[:,None]
    if route in ("causal","no_text"):
        allowed |= (col>=start[:,None])&(col<r8[:,None])
    mask[torch.arange(len(pos),device=pos.device),0,r8] = allowed
    return mask


@torch.no_grad()
def forward(net,x,pos,route,capture=False,tokens=None):
    early = "no_peers" if route=="drop_early" else "causal" if route=="drop_late" else route
    mask = mask_for(pos,x.shape[1],early)
    rows = torch.arange(len(x),device=x.device)
    r8 = diag.lm.starts(pos)+7
    layers = net.base.model.layers
    states = []
    def save(module,args,h):
        states.append(h[rows,r8])
    with ExitStack() as stack:
        if capture:
            for layer in layers:
                stack.callback(layer.register_forward_hook(save).remove)
        if route in ("drop_early","drop_late"):
            late = mask_for(pos,x.shape[1],"causal" if route=="drop_early" else "no_peers")
            def change(module,args):
                mask.copy_(late)
            stack.callback(layers[10].register_forward_pre_hook(change).remove)
        with diag.monitor(net,mask):
            z = net(x,pos,3,mask=mask,tokens=tokens).float()
    return z,torch.stack(states) if capture else None


@torch.no_grad()
def witness(net,x,pos,roles):
    edit = (roles>=1)&(roles<=3)
    altered = x.masked_fill(edit,13)
    check(bool((altered!=x).any(1).all()),"Degenerate perturbation")
    result = dict(n=len(x),edited=int((altered!=x).sum()))
    for name in ("self_only","no_text"):
        z,h = forward(net,x,pos,name,True)
        other,v = forward(net,altered,pos,name,True)
        check(len(h)==36 and torch.isfinite(h).all() and torch.isfinite(v).all(),"Bad trace")
        changed = (v!=h).flatten(1).any(1)
        if name=="self_only":
            check(not changed.any() and torch.equal(z,other),"R8 isolation failed")
        else:
            check(not changed[0],"An input-independent first layer read text")
        result[name] = dict(changed_calls=(torch.where(changed)[0]+1).tolist(),
                            changed_scores=int((z!=other).any(1).sum()),max_abs=float((z-other).abs().max()))
    tokens = net.reasoning_tokens.clone()
    tokens[:7].zero_()
    a = forward(net,x,pos,"no_peers")[0]
    b = forward(net,x,pos,"no_peers",tokens=tokens)[0]
    check(torch.equal(a,b),"R1–7 still affect isolated R8")
    return dict(result,no_peers_zero_exact=True)


def inventory():
    path = ROOT/SOURCE/ARM/"s42"
    index = dt.index_rows("dev")
    names = ("config.json","train.json","eval_dev.json","best.pt","dev.npz","candidates.npz","initial.npz")
    check(all((path/f).resolve()==path/f for f in names),"Unsafe source")
    cfg,t,ev = (read(path/f) for f in names[:3])
    hashes = {f:digest(path/f) for f in names}
    for doc in (cfg,t,ev):
        match(doc,arm=ARM,run_id=SOURCE,seed=42,deterministic=True,params=596058112,new_params=8192)
    spec = dispatch.train.ARMS[ARM]
    match(cfg,smoke=False,short=False,mode="causal",gate_path="P0",arm_spec=spec,**spec)
    match(cfg["hyperparameters"],micro_scale=1.,schedule_steps=801,selection_steps=[267,534,801])
    match(t,smoke=False,short=False,updates=801,selection_k=3)
    check(len(t["history"])==3,"Missing epochs")
    for doc in (t,ev):
        match(doc,config_sha256=hashes["config.json"],checkpoint_sha256=hashes["best.pt"],
              candidates_sha256=hashes["candidates.npz"])
    match(ev,n=len(index),budgets=[1,2,3],exact_selected=True,split="dev",eval_index_sha256=digest(INDEX),
          train_sha256=hashes["train.json"],dev_sha256=hashes["dev.npz"],initial_sha256=hashes["initial.npz"],
          source_sha256=cfg["source_sha256"],precision=cfg["precision"],model_sha256=cfg["model_sha256"])
    for key,h in cfg["source_sha256"].items():
        check(digest(dt.tr.ROOT/key)==h,"Changed source "+key)
    native = audit.load_scores(path/"dev.npz",index,[1,2,3])[:,2]
    audit.verify_candidates(t,path/"candidates.npz",index,native)
    base = dict(ids=np.array([r["example_id"] for r in index]),gold=np.array([r["answer"] for r in index]),
                groups=np.array([r["stem_group"] for r in index]),native=native)
    stamp = dict(source_run=SOURCE,source_hashes=hashes,chosen=t["chosen"],index_sha256=digest(INDEX),
                 code={f:digest(HERE/f) for f in ("latent_last_route.py","latent_util_dispatch.py",
                       "latent_token_diagnostics.py","latent_util_report.py","latent_probe.py")})
    return path,cfg,ev,base,stamp


@torch.no_grad()
def replay(net,ds,roles,expected):
    batches,y,_ = ds
    results = {k:torch.empty(len(y),4,device=y.device) for k in ROUTES}
    with dt.autocast_ctx(y.device):
        x,pos,ix = batches[0]
        proof = dict(witness(net,x,pos,roles),batch=0,indices=ix.tolist())
        for i,(x,pos,ix) in enumerate(batches):
            for name in ROUTES:
                results[name][ix] = forward(net,x,pos,name)[0]
            if (i+1)%6==0:
                print("batches",i+1,"of",len(batches),flush=True)
    arrays = {key:z.cpu().numpy() for key,z in results.items()}
    check(np.array_equal(arrays["native"],expected),"Native V42B K3 changed")
    check(all(np.isfinite(z).all() for z in arrays.values()),"Nonfinite logits")
    return arrays,proof


def run(run_id,out):
    gpu = dispatch.card()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    device = torch.device("cuda")
    check(torch.cuda.device_count()==1 and gpu["physical_index"] in (4,5,6,7),"One authorized GPU required")
    path,cfg,ev,base,stamp = inventory()
    info = dispatch.train.provenance(device,dispatch.train.ARMS[ARM])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,backbone = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = dispatch.train.UtilModel(backbone,ARM,42).to(device)
    dt.reload_model(net,path/"best.pt").requires_grad_(False)
    match(ev["tokens"],sha256=dispatch.train.tensor_sha(net.reasoning_tokens))
    check(net.base.config._attn_implementation=="sdpa" and net.spec["readout"]=="last_lm","Wrong head")
    rows = diag.replay.dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    diag.lm.validate_batches(ds)
    check(len(ds[0])==36 and ds[2]==323547 and sum(x.numel() for x,_,_ in ds[0])==328887,"Batch drift")
    x,pos,ix = ds[0][0]
    roles = diag.replay.role_batches([rows[i] for i in ix.tolist()],tok,[(x,pos,torch.arange(len(x)))])[0][0]
    dt.sync(device,reset=True)
    start = time.perf_counter()
    values,proof = replay(net,ds,roles,base["native"])
    dt.sync(device)
    elapsed = time.perf_counter()-start
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**dict(base,**values))
    rank.write(out/"summary.json",dict(**stamp,run_id=run_id,arm=ARM,seed=42,k=3,split="dev",n=len(rows),
               card=gpu,environment=info["environment"],proof=proof,seconds=elapsed,peak_gib=dt.peak(device),
               exact_native=True,backend="MATH",layers=list(diag.CALLS),scores_sha256=digest(out/"scores.npz")))
    print(out,proof,flush=True)


def analyze(a):
    values = {k:a[k] for k in ROUTES}
    y,groups = a["gold"],a["groups"]
    pairs = [(k,"causal") for k in ROUTES[2:]] + [("causal","native"),("no_text","self_only"),
            ("no_peers","self_only"),("drop_early","drop_late"),("no_text","no_peers")]
    paired = probe.compare(values,y,groups,pairs)
    def logp(z):
        v = z.astype(float)-z.max(1,keepdims=True)
        return v-np.log(np.exp(v).sum(1,keepdims=True))
    for r in paired:
        p,q = logp(values[r["right"]]),logp(values[r["left"]])
        r.update(kl=float((np.exp(p)*(p-q)).sum(1).mean()),
                 tv=float(np.abs(np.exp(p)-np.exp(q)).sum(1).mean()/2))
    return dict(metrics=probe.statistics(values,y),paired=paired,
                counts={k:np.bincount(v.argmax(1),minlength=4).tolist() for k,v in values.items()})


def render(s):
    m = s["metadata"]
    w = m["proof"]
    lines = ["# V42B · 末行隐式位置的读取路径","",
             f"开发集种子 42，K3，物理卡 {m['card']['physical_index']}。原生分数逐值复现。"
             "冻结已在开发集选轮的权重，干预改变可见性，不能替代匹配训练或证明推理分工。","",
             "除 native 外统一 SDPA MATH 和原始批形。causal 为显式因果。只改变 R8 查询，保留自读。"
             "no_peers 禁读 R1–7，no_text 禁读隐式区之前全部文字和模板，self_only 同时禁读二者。"
             "drop_early 和 drop_late 分别仅在零基 0–9、10–27 层禁读 R1–7，各 18 次调用。"
             "其余位置保持原有因果可见性。晚期屏蔽不会移除已写入 R8 的信息。","",
             f"首批 {w['n']} 题原位替换题干、问题和选项。self_only 的 36 次 R8 状态和分数均逐值相同，"
             f"no_text 有 {w['no_text']['changed_scores']} 题分数改变。no_peers 额外置零 R1–7 后分数逐值相同。","",
             "|路径|正确|准确率%|Top2%|NLL|Brier|预测A/B/C/D|","|"+"---|"*7]
    for k,r in s["metrics"].items():
        lines.append(f"|{k}|{r['correct']}|{100*r['top1']:.3f}|{100*r['top2']:.3f}|"
                     f"{r['nll']:.5f}|{r['brier']:.5f}|"+"/".join(map(str,s["counts"][k]))+"|")
    lines += ["","左减右，改对错和 KL（nat）以右侧为起点。按题干同步重抽 10,000 次（62194）。"
              "区间不含训练随机性，未校正多重比较。","",
              "|比较|差pp|95%区间|改对|改错|换答|KL|总变差|错误Jaccard|","|"+"---|"*9]
    for r in s["paired"]:
        jac = r["error_jaccard"]
        lines.append(f"|{r['left']} − {r['right']}|{r['delta_pp']:+.4f}|{r['ci95']}|{r['fixed']}|"
                     f"{r['spoiled']}|{r['changed']}|{r['kl']:.6g}|{r['tv']:.6g}|{round(jac,5) if jac is not None else '—'}|")
    return "\n".join(lines)+"\n"


def report(run_id,out,folder):
    _,cfg,_,base,stamp = inventory()
    meta = read(out/"summary.json")
    match(meta,**stamp,run_id=run_id,arm=ARM,seed=42,k=3,split="dev",n=1562,exact_native=True,
          backend="MATH",layers=list(diag.CALLS),scores_sha256=digest(out/"scores.npz"))
    match(meta["proof"],batch=0,no_peers_zero_exact=True)
    match(meta["proof"]["self_only"],changed_calls=[],changed_scores=0,max_abs=0.)
    check(meta["card"]["physical_index"] in (4,5,6,7),"Wrong device")
    match(meta["environment"],visible_devices_env=meta["card"]["uuid"])
    check(rank.report._environment(meta["environment"])==rank.report._environment(cfg["environment"]),"Environment")
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for key,v in base.items():
        check(np.array_equal(data[key],v),"Changed "+key)
    check(all(data[k].shape==(1562,4) and data[k].dtype==np.float32 and np.isfinite(data[k]).all()
              for k in ROUTES),"Invalid scores")
    s = dict(metadata=meta,**analyze(data))
    print(probe.publish(folder,s,render(s),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_readpath01")
    p.add_argument("--report",action="store_true")
    args = p.parse_args()
    out = dt.tr.run_dir(args.run_id,ARM,42)
    folder = out.parents[1]/"reports/dev42"
    check(args.run_id not in (SOURCE,"reference") and out.resolve()==out and folder.resolve()==folder
          and not folder.exists(),"Unsafe or existing destination")
    if args.report:
        report(args.run_id,out,folder)
    else:
        check(not out.exists(),"Replay already exists")
        run(args.run_id,out)
