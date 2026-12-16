"""Seed-42 A/B/C/D repeated dev timing with one shared resident backbone and strict reloads."""
import argparse
import gc
import os
from pathlib import Path
import re
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import latent_token_train as training, latent_token_report as audit
from attention.latent_token_model import LatentModel, validate_batches
from attention.preservation_timing import now
from attention.short_joint import ShortJoint, dt
from permutation import dev_rows
from rank_audit import ROOT, require, read, sha, write

# Balanced positions and first-order carryover. C and D always get the same order in a round.
ORDERS = ("ABDC","BCAD","CDBA","DACB")
BUDGETS = ((1,2,3),(2,3,1),(3,1,2),(3,2,1))
NAMES = dict(A="B0",B="V3B",C="T1C",D="V3D")


def sources(source_run,info):
    rows,_,prior,shared = audit.old.load("u001",[42])
    resources = {"A":prior["B0"],"C":prior["T1C"]}
    batches = audit.cost.batches()
    for arm,control in (("B","A"),("D","C")):
        _,item = audit.load_cell(source_run,NAMES[arm],42,rows,shared,batches,resources[control][0])
        resources[arm] = [item]
    audit.init_checks(resources)
    records,expected = {},{}
    for arm,name in NAMES.items():
        ref = resources[arm][0]
        run = {"A":"decision01","C":"t101"}.get(arm,source_run)
        path = dt.tr.run_dir(run,name,42)
        hashes = ref["sha256"]
        cfg = read(path/"config.json")
        require(cfg["run_id"]==run and cfg["arm"]==name and cfg["seed"]==42,"Unexpected source")
        dt._check_provenance(cfg,dict(info,source_sha256=cfg["source_sha256"]))
        ks = [1] if arm in "AB" else [1,2,3]
        require(cfg["budgets"]==ks and all(sha(path/k)==hashes[k] for k in ("dev.npz","config.json")),
                "Changed inputs")
        with np.load(path/"dev.npz",allow_pickle=False) as data:
            z = data["logits"]
            dt.validate_score_arrays(data["ids"],data["gold"],z,rows,ks)
        require(z.dtype==np.float32,"Invalid logit dtype")
        expected[arm] = {k:z[:,j] for j,k in enumerate(ks)}
        records[arm] = dict(run_id=run,arm=name,seed=42,chosen=ref["chosen"],sha256=hashes,
                            source_sha256=cfg["source_sha256"],params=cfg["params"])
    return records,expected


def load_net(lm,arm,path):
    if arm=="A":
        net = dt.Decision(lm,"B0")
    elif arm=="C":
        net = ShortJoint(lm,"T1C")
    else:
        net = LatentModel(lm,NAMES[arm],42)
    require(net.base is lm,"Backbone was copied")
    return dt.reload_model(net.to(lm.lm_head.weight.device),path)


@torch.no_grad()
def measure(net,ds,k,expected):
    batches,y,_ = ds
    device = y.device
    net.eval()
    with dt.autocast_ctx(device):
        net(*batches[0][:2],k)
    dt.sync(device,reset=True)
    resident = torch.cuda.memory_allocated(device) if device.type=="cuda" else 0
    start = time.perf_counter()
    scores = torch.empty((len(y),4),device=device,dtype=torch.float32)
    with dt.autocast_ctx(device):
        for x,pos,ix in batches:
            scores[ix] = net(x,pos,k).float()
    dt.sync(device)
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0
    values = scores.cpu().numpy()
    require(np.isfinite(values).all() and np.array_equal(values,expected),f"K{k} archived logits differ")
    require(seconds>0 and (device.type=="cpu" or peak>=resident>0),"Invalid timing or peak")
    return dict(seconds=seconds,ms_per_sample=seconds*1000/len(y),batch_count=len(batches),
                resident_bytes=resident,peak_bytes=peak,peak_gib=peak/2**30,exact_logits=True)


def benchmark(lm,ds,paths,expected):
    samples = []
    for r,(order,ks) in enumerate(zip(ORDERS,BUDGETS,strict=True),1):
        for slot,arm in enumerate(order,1):
            net = load_net(lm,arm,paths[arm])
            require(set(net.spec["budgets"])==set(expected[arm]),"Unexpected budget axis")
            for k in ks:
                if k not in expected[arm]:
                    continue
                started = now()
                item = measure(net,ds,k,expected[arm][k])
                samples.append(dict(arm=arm,k=k,repeat=r,slot=slot,start_utc=started,end_utc=now(),**item))
                print("round",r,arm,k,"seconds",round(item["seconds"],5),"exact",flush=True)
            del net
            gc.collect()
    return samples


def summarize(samples):
    table = {(r["arm"],r["k"],r["repeat"]):r for r in samples}
    require(len(samples)==len(table)==32 and all(r["exact_logits"] and r["seconds"]>0 for r in samples),
            "Incomplete or duplicate measurements")
    results,pairs = {},{}
    for a in NAMES:
        for k in ([1] if a in "AB" else [1,2,3]):
            entries = [table[a,k,i] for i in range(1,5)]
            seconds = [r["seconds"] for r in entries]
            results[f"{a}@{k}"] = dict(seconds=seconds,mean_ms=float(np.mean([r["ms_per_sample"] for r in entries])),
                    peaks=[r["peak_gib"] for r in entries],peak_gib=max(r["peak_gib"] for r in entries))
            if a in "BD":
                control = "A" if a=="B" else "C"
                ratios = [s/table[control,k,i]["seconds"] for i,s in enumerate(seconds,1)]
                pairs[f"{a}/{control}@{k}"] = dict(ratios=ratios,mean=float(np.mean(ratios)),
                        median=float(np.median(ratios)),mean_change_pct=float(100*(np.mean(ratios)-1)))
    return results,pairs


def render(s):
    def show(vals):
        return " / ".join(f"{v:.6f}" for v in vals)
    lines = [f"# V3 统一重复计时 · {s['run_id']}","",
             f"种子 42，物理卡 {s['card']['physical_index']}，{s['environment']['gpu']['name']}，"
             f"UUID {s['card']['uuid']}。UTC {s['start_utc']} 至 {s['end_utc']}。",
             "",f"A 和 C 为 decision01/B0、t101/T1C。B 和 D 为 {s['source_run']} 的 V3B、V3D，"
             "增加 8 个隐式位置。四轮顺序为 " + "、".join(ORDERS)+"，每组在每个次序出现一次。"
             "循环组两两采用同轮同预算顺序 " + "、".join("".join(map(str,ks)) for ks in BUDGETS)+"。",
             "", "单个主干常驻，逐组严格重载。输入预先分词并驻留 GPU，36 批覆盖开发集 1,562 题。"
             "每次先预热首批、同步、重置峰值，再对完整预算从头计时。计入嵌入、拼接、原始前向、"
             "末位四项读出和分数归位。排除加载、分词、预热和事后校验。32 次分数均逐值匹配原始 dev.npz。",
             "", "|组与预算|四轮秒数|平均毫秒/题|四轮峰值 GiB|最大 GiB|","|---|---|---|---|---|"]
    for key,r in s["results"].items():
        lines.append(f"|{key}|{show(r['seconds'])}|{r['mean_ms']:.6f}|{show(r['peaks'])}|{r['peak_gib']:.6f}|")
    lines += ["","## 同轮同预算的插入前后耗时比","",
              "|比较|四轮比值|均值|中位数|平均变化%|","|---|---|---|---|---|"]
    for key,r in s["pairs"].items():
        lines.append(f"|{key}|{show(r['ratios'])}|{r['mean']:.6f}|{r['median']:.6f}|{r['mean_change_pct']:+.3f}|")
    lines += ["","比值为含隐式位置组除以同轮对照组，含 8 个位置带来的额外序列计算和拼接开销。"
              "完整预算结束时统一同步，历史逐批同步的耗时不参与比较。峰值为 PyTorch 实际分配显存，含当前模型与常驻输入。各组串行运行，卡上其他负载和温度"
              "仍可能影响结果。四轮仅反映计时波动，不能替代跨种子评估。"]
    return "\n".join(lines)+"\n"


def run(source_run,run_id):
    require(source_run!=run_id and all(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*",k) for k in (source_run,run_id)),
            "Invalid source or output")
    root = ROOT/run_id
    out = root/"reports/dev42"
    require(out.resolve()==out and not out.exists() and
            (not root.exists() or all(f.name=="logs" for f in root.iterdir())),"Unsafe or existing run")
    card = training.card()
    require(audit.old.joint.CARDS.get(card["uuid"])==card["physical_index"],"Unexpected hardware")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    device = dt.select_device()
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one CUDA GPU")
    info = training.provenance(device,training.ARMS["V3D"])
    require(info["environment"]["visible_devices_env"]==card["uuid"],"GPU UUID mismatch")
    records,expected = sources(source_run,info)
    paths = {a:dt.tr.run_dir(r["run_id"],r["arm"],42)/"best.pt" for a,r in records.items()}
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    require(all(p.dtype==torch.bfloat16 for p in lm.parameters()),"Expected BF16 backbone")
    rows = dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    validate_batches(ds)
    require(len(ds[0])==36 and ds[2]==323547 and sum(x.numel() for x,_,_ in ds[0])==328887,"Batch drift")
    start = now()
    samples = benchmark(lm,ds,paths,expected)
    end = now()
    for a,path in paths.items():
        require(sha(path)==records[a]["sha256"]["best.pt"],"Checkpoint changed during timing")
    results,pairs = summarize(samples)
    summary = dict(run_id=run_id,source_run=source_run,split="dev",seed=42,n=len(rows),card=card,
              start_utc=start,end_utc=end,environment=info["environment"],precision=info["precision"],
              records=records,samples=samples,orders=ORDERS,budget_orders=BUDGETS,warmup_batches=1,
              results=results,pairs=pairs,script_sha256=sha(Path(__file__)),index_sha256=sha(dt.tr.EVAL_INDEX))
    md = render(summary)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"summary.json",summary)
    (out/"report.md").write_text(md,encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--source-run",default="latent_token01")
    run(**vars(parser.parse_args()))
