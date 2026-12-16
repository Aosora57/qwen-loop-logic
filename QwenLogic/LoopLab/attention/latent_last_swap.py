"""V42B K3 dev paired R1–7 swaps with native R8 readout, frozen seed 42."""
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
import latent_last_route as route
import latent_aux_swap as aux
from verify_decision import check, read, digest, match

dt,rank,dispatch,diag = route.dt,route.rank,route.dispatch,route.diag
swap,subset = aux.swap,aux.subset
ARM = route.ARM
POINTS = ("step3","after18","after23","after26","after27")
NEXT = (10,19,24,27,28)
MODES = ("direct","norm")


def inventory():
    path,cfg,ev,base,stamp = route.inventory()
    data,proof = subset.load(aux.DONORS)
    for key in ("ids","groups","gold"):
        check(np.array_equal(data[key],base[key]),"Donor archive mismatch "+key)
    base.update(lengths=data["lengths"],donors=data["donors"],points=POINTS,kinds=swap.KINDS,modes=MODES)
    check(int(subset.cohorts(base)["exact"].sum())==1319,"Changed exact subset")
    stamp.update(donor_archive=proof,backend="native_sdpa",replaced=[1,2,3,4,5,6,7])
    for name in ("latent_last_swap.py","latent_aux_swap.py","latent_swap.py","latent_swap_subset.py"):
        stamp["code"][name] = digest(HERE/name)
    return path,cfg,ev,base,stamp


def trace(net,x,pos):
    saved = {}
    with ExitStack() as stack:
        for i in (18,23):
            def save(module,args,out,i=i):
                saved[f"after{i}"] = out
            stack.callback(net.base.model.layers[i].register_forward_hook(save).remove)
        with diag.monitor(net):
            z,h = swap.trace(net,x,pos)
    saved.update(step3=h["step3"],after26=h["before27"],after27=h["after27"],rope=h["rope"],pos=h["pos"])
    return z,saved


def locations(pos):
    row,col = swap.locations(pos)
    return row,col[:,:7]


def resume(net,start,h,cache,pos):
    if start<28:
        h = net.segment(h,start,28,cache["rope"],cache["pos"])
    idx = torch.arange(len(h),device=h.device)
    last = net.base.model.norm(h[idx,diag.lm.starts(pos)+7])
    with torch.autocast(device_type=h.device.type,enabled=False):
        return last.float()@net.base.lm_head.weight[32:36].float().T


def controls(z,native):
    check(z.shape==(len(POINTS),len(swap.KINDS),len(MODES),len(native),4) and
          z.dtype==np.float32 and np.isfinite(z).all(),"Unexpected logits")
    check((z[:,0]==native).all(),"Self exchange drift")
    check((z[-1]==native).all(),"Post-layer 27 exchange affects readout")


@torch.no_grad()
def replay(net,batches,donors,expected):
    device = batches[0][0].device
    n = len(expected)
    check(not net.training and net.n_tokens==8 and donors.shape==(len(swap.KINDS),n),"Wrong swap setup")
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
                    slots[key] = h.new_empty((n,7,h.shape[-1]))
                slots[key][ix] = h[loc]
        check(np.array_equal(native.cpu().numpy(),expected),"Native V42B differs from archive")
        check(all(bool((s.float().norm(dim=-1)>0).all()) for s in slots.values()),"Undefined norm match")
        scores = torch.empty((len(POINTS),len(swap.KINDS),len(MODES),n,4),device=device)
        for b,(x,pos,ix) in enumerate(batches):
            z,cache = trace(net,x,pos)
            check(torch.equal(z,native[ix]),"Nonrepeatable baseline")
            loc = locations(pos)
            for a,key in enumerate(POINTS):
                for j,ids in enumerate(donor_ix):
                    donor = slots[key][ids[ix]]
                    for k,mode in enumerate(MODES):
                        values = swap.replace(cache[key],loc,donor,mode)
                        scores[a,j,k,ix] = resume(net,NEXT[a],values,cache,pos)
            if (b+1)%6==0:
                print("complete",b+1,"of",len(batches),flush=True)
    result = scores.cpu().numpy()
    controls(result,expected)
    return result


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
    for _,pos,ix in ds[0]:
        check(np.array_equal(base["lengths"][ix.cpu().numpy()],pos[:,-1].cpu().numpy()+1),"Length mismatch")
    dt.sync(device,reset=True)
    start = time.perf_counter()
    scores = replay(net,ds[0],base["donors"],base["native"])
    dt.sync(device)
    elapsed = time.perf_counter()-start
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**base,scores=scores)
    rank.write(out/"summary.json",dict(**stamp,run_id=run_id,arm=ARM,seed=42,k=3,split="dev",n=len(rows),
               card=gpu,environment=info["environment"],seconds=elapsed,peak_gib=dt.peak(device),
               exact_native=True,scores_sha256=digest(out/"scores.npz")))
    print(out,elapsed,flush=True)


def analyze(data):
    y,native,z = data["gold"],data["native"],data["scores"]
    controls(z,native)
    pred = native.argmax(1)
    result = {}
    for cohort,keep in subset.cohorts(data).items():
        groups = data["groups"][keep]
        rows,columns,entries = [],[],[]
        for i,point in enumerate(POINTS):
            for j,kind in enumerate(swap.KINDS):
                ix = data["donors"][j,keep]
                for k,mode in enumerate(MODES):
                    logits = z[i,j,k,keep]
                    r,v = aux.effect(logits,native[keep],y[keep],y[ix],pred[ix])
                    hit = logits.argmax(1)==y[keep]
                    r.update(point=point,kind=kind,mode=mode,correct=int(hit.sum()),accuracy=float(hit.mean()),ci95_pp={})
                    for name in ("gold","pred"):
                        v[name+"_net"] = v[name+"_in"]-v[name+"_out"]
                    for name,delta in v.items():
                        entries.append((r,name))
                        columns.append(delta)
                    rows.append(r)
        for (r,name),ci in zip(entries,swap.bootstrap(groups,columns),strict=True):
            r["ci95_pp"][name] = (100*ci).round(6).tolist()
        result[cohort] = dict(n=int(keep.sum()),stems=len(set(groups)),rows=rows,
                              native_correct=int((pred[keep]==y[keep]).sum()))
    return result


def render(result):
    lines = ["# V42B · 仅交换 R1–7","",
             "开发集种子 42，K3。原生、自换、末层后交换均逐值核验。保留受体 R8、其他位置和位置编码。"
             "step3 为第三次循环更新后，after 为零基层号之后。direct 直接替换，norm 逐行匹配受体范数。"
             "沿用 latent_swap01 固定供体，标签仅用于离线配对和统计。exact 要求三类跨题供体均严格等长。"
             "交换可能引起分布偏移，不能单独证明推理分工。","",
             "均相对原生。转入和转出按供体真值计算，概率变化以百分点计，KL 为原生到交换的自然对数散度。"
             "按受体题干同步重抽 10,000 次（62194），固定供体，未校正多重比较。完整区间及供体原预测方向见 JSON。",""]
    for name,s in result.items():
        lines += [f"## {name} · {s['n']} 题，原生正确 {s['native_correct']}","",
                  "|交换点|供体|方式|正确|准确率%|改对|改错|换答|转入|转出|净转入|供体ΔP|受体ΔP|KL|","|"+"---|"*14]
        for r in s["rows"]:
            g = r["donor"]
            lines.append(f"|{r['point']}|{r['kind']}|{r['mode']}|{r['correct']}|{100*r['accuracy']:.3f}|"
                         f"{r['fixed']}|{r['spoiled']}|{r['changed']}|{g['toward']}|{g['away']}|{g['net']:+d}|"
                         f"{100*g['delta']:+.4f}|{100*r['truth']['delta']:+.4f}|{r['kl']:.6g}|")
        lines += ["","异标签配对 95% 区间（百分点）","",
                  "|点|方式|准确率差|换答率|净转入率|供体ΔP|受体ΔP|","|"+"---|"*7]
        for r in s["rows"]:
            if r["kind"]=="different":
                ci = r["ci95_pp"]
                lines.append(f"|{r['point']}|{r['mode']}|{ci['correct']}|{ci['flip']}|{ci['gold_net']}|"
                             f"{ci['gold_p']}|{ci['truth_p']}|")
        lines.append("")
    return "\n".join(lines)


def report(run_id,out,folder):
    _,cfg,_,base,stamp = inventory()
    meta = read(out/"summary.json")
    match(meta,**stamp,run_id=run_id,arm=ARM,seed=42,k=3,split="dev",n=1562,exact_native=True,
          scores_sha256=digest(out/"scores.npz"))
    check(meta["card"]["physical_index"] in (4,5,6,7),"Wrong device")
    match(meta["environment"],visible_devices_env=meta["card"]["uuid"])
    check(rank.report._environment(meta["environment"])==rank.report._environment(cfg["environment"]),"Environment")
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for key,v in base.items():
        check(np.array_equal(data[key],v),"Changed "+key)
    results = analyze(data)
    print(route.probe.publish(folder,dict(metadata=meta,cohorts=results),render(results),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_lswap01")
    p.add_argument("--report",action="store_true")
    args = p.parse_args()
    out = dt.tr.run_dir(args.run_id,ARM,42)
    folder = out.parents[1]/"reports/dev42"
    check(args.run_id not in (route.SOURCE,aux.DONORS,"reference") and out.resolve()==out and folder.resolve()==folder
          and not folder.exists(),"Unsafe or existing destination")
    if args.report:
        report(args.run_id,out,folder)
    else:
        check(not out.exists(),"Replay already exists")
        run(args.run_id,out)
