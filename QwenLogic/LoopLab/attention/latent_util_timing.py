"""Single-card frozen K3 timing for T1C, V3D and selected V4 heads."""
import argparse
import gc
import os
from pathlib import Path
import re
import sys

if __name__=="__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from attention import latent_util_dispatch as dispatch, latent_util_report as audit
from attention import latent_token_timing as timing
from attention.latent_probe import publish
from attention.latent_token_timing import dt,now,ROOT,sha,require,read

BASE = ("T1C","V3D")


def orders(arms):
    require(arms and len(arms)==len(set(arms)) and set(arms)<=set(audit.ARMS),"Invalid V4 arms")
    first = BASE+tuple(arms)
    rotated = first[2:]+first[:2]
    return (first,rotated,first[::-1],rotated[::-1])


def benchmark(lm,ds,schedule,paths,expected):
    samples = []
    for i,order in enumerate(schedule,1):
        for slot,a in enumerate(order,1):
            if a in BASE:
                net = timing.load_net(lm,"C" if a=="T1C" else "D",paths[a])
            else:
                net = dispatch.train.UtilModel(lm,a,42).to(lm.lm_head.weight.device)
                dt.reload_model(net,paths[a])
            require(net.base is lm,"Backbone copy")
            if i==1:
                warm = dt.predict(net,ds,3)[0].cpu().numpy()
                require(np.array_equal(warm,expected[a]),"Full warmup mismatch")
            start = now()
            stats = timing.measure(net,ds,3,expected[a])
            samples.append(dict(arm=a,repeat=i,slot=slot,start_utc=start,end_utc=now(),**stats))
            print(i,a,"K3",round(stats["seconds"],5),"exact",flush=True)
            del net
            gc.collect()
    return samples


def summarize(samples,schedule):
    require([(s["repeat"],s["slot"],s["arm"]) for s in samples]==
            [(i,j,a) for i,row in enumerate(schedule,1) for j,a in enumerate(row,1)] and
            all(s["exact_logits"] and 0<s["seconds"]<float("inf") for s in samples),"Invalid timing ledger")
    results,pairs = {},{}
    for arm in schedule[0]:
        rows = [s for s in samples if s["arm"]==arm]
        results[arm] = dict(seconds=[s["seconds"] for s in rows],peak_gib=max(s["peak_gib"] for s in rows),
                            mean_ms=float(np.mean([s["ms_per_sample"] for s in rows])))
    for a,b in [(a,"T1C") for a in results if a!="T1C"]+list(audit.CONTROLS)+[("V41A","V3D")]:
        if a in results and b in results:
            ratios = np.array(results[a]["seconds"])/results[b]["seconds"]
            pairs[a+"/"+b] = dict(ratios=ratios.tolist(),mean=float(ratios.mean()),median=float(np.median(ratios)))
    return results,pairs


def render(s):
    def show(xs):
        return " / ".join(f"{x:.5f}" for x in xs)
    lines = ["# V4 同卡 K3 时延复核","",
             f"物理卡 {s['card']['physical_index']}，{s['card']['uuid']}。种子 42，主头，开发集 1,562 题。"
             "首轮各模型先预热全部 36 批，每次计时前另预热首批。四轮每题四项分数逐值匹配各自归档。",
             "单主干串行重载，分词输入驻留 GPU。计入拼接、K3 前向、主读出与分数归位，"
             "排除加载、分词、预热、辅助头与事后校验。峰值含模型和输入。",""]
    lines += [f"{i}. "+" → ".join(row) for i,row in enumerate(s["orders"],1)]
    lines += ["","|模型|四轮秒数|平均毫秒/题|最高分配 GiB|","|---|---|---:|---:|"]
    for k,r in s["results"].items():
        lines.append(f"|{k}|{show(r['seconds'])}|{r['mean_ms']:.5f}|{r['peak_gib']:.4f}|")
    lines += ["","|同轮耗时比|四轮比值|均值|中位数|","|---|---|---:|---:|"]
    for k,r in s["pairs"].items():
        lines.append(f"|{k}|{show(r['ratios'])}|{r['mean']:.5f}|{r['median']:.5f}|")
    return "\n".join(lines+["","共享卡负载、温度与进程调度仍会影响结果。仅描述本轮同卡波动，"
                           "不与历史异卡计时合并，也不据此宣称加速。"])+"\n"


def run(run_id,source_run,arms):
    schedule = orders(arms)
    out = ROOT/run_id/"reports/dev42"
    require(all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*",a) for a in (run_id,source_run))
            and run_id not in (source_run,"t101","latent_token01","reference")
            and out.resolve()==out and not out.exists(),"Invalid output")
    card = dispatch.card()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    device = dt.select_device()
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one GPU")
    info = dispatch.train.provenance(device,dispatch.train.ARMS[arms[0]])
    audit.verify_card(dict(info["environment"],physical_card=card))
    _,values,records = audit.load(source_run,arms)
    paths,expected,refs = {},{},{}
    for a in schedule[0]:
        r = records[a]
        paths[a] = ROOT/r["run_id"]/a/"s42/best.pt"
        cfg = read(paths[a].with_name("config.json"))
        # audit.load already verifies source hashes against each historical arm's own implementation.
        dt._check_provenance(cfg,dict(info,source_sha256=cfg["source_sha256"]))
        expected[a] = values[a+"@3"]
        refs[a] = {k:r[k] for k in ("run_id","chosen","sha256")}
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    rows = timing.dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    timing.validate_batches(ds)
    require(len(ds[0])==36 and ds[2]==323547 and sum(x.numel() for x,_,_ in ds[0])==328887 and
            all(p.dtype==torch.bfloat16 for p in lm.parameters()),"Batch or dtype drift")
    samples = benchmark(lm,ds,schedule,paths,expected)
    require(all(sha(p)==refs[a]["sha256"]["best.pt"] for a,p in paths.items()),"Checkpoint changed")
    results,pairs = summarize(samples,schedule)
    s = dict(run_id=run_id,source_run=source_run,seed=42,split="dev",n=len(rows),budget=3,card=card,
             environment=info["environment"],precision=info["precision"],sources=refs,orders=schedule,
             samples=samples,results=results,pairs=pairs,index_sha256=sha(dt.tr.EVAL_INDEX),
             scripts={p.name:sha(p) for p in map(Path,(__file__,timing.__file__,dispatch.__file__,audit.__file__))})
    print(publish(out,s,render(s),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_util_time01")
    p.add_argument("--source-run",default="latent_util_train01")
    p.add_argument("--arms",nargs="+",choices=audit.ARMS,required=True)
    run(**vars(p.parse_args()))
