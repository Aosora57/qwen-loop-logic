"""V4-1A K3 exchanges on the original V4-0B donor table. Dev only, seed 42."""
import argparse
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
import latent_swap as swap
import latent_swap_subset as subset
import latent_util_mechanism as mechanism
from verify_decision import ROOT, check, match, digest, read

TRAIN = "latent_util_train01"
DONORS = "latent_swap01"
train,dt = dispatch.train,swap.dt


def inputs():
    data,old = subset.load(DONORS)
    ref,cfg,ev,expected,_ = mechanism.source("V41A",TRAIN)
    check(int(subset.cohorts(data)["exact"].sum())==1319,"Changed strict subset")
    code = {f:digest(HERE/f) for f in ("latent_aux_swap.py","latent_util_dispatch.py",
                                       "latent_util_mechanism.py","latent_swap_subset.py","latent_swap.py")}
    return data,expected[:,2].numpy(),cfg,ev,dict(source=ref,donors=old,scripts=code)


def run(run_id,out):
    gpu = dispatch.card()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    device = torch.device("cuda")
    check(torch.cuda.device_count()==1 and gpu["physical_index"] in (4,5,6,7),"Use a single authorized GPU")
    data,native,cfg,ev,meta = inputs()
    info = train.provenance(device,train.ARMS["V41A"])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,base = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = train.UtilModel(base,"V41A",42).to(device)
    dt.reload_model(net,ROOT/TRAIN/"V41A/s42/best.pt").requires_grad_(False)
    check(net.base.config._attn_implementation=="sdpa" and net.spec["readout"]=="answer","Native path changed")
    match(ev,classifier_sha256=train.hashes(net))
    match(ev["tokens"],sha256=train.tensor_sha(net.reasoning_tokens))
    rows = swap.diag.replay.dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    train.base.validate_batches(ds)
    check(len(ds[0])==36 and ds[2]==323547,"Unexpected batches")
    for _,pos,ix in ds[0]:
        check(np.array_equal(data["lengths"][ix.cpu().numpy()],pos[:,-1].cpu().numpy()+1),"Changed length")
    dt.sync(device,reset=True)
    start = time.perf_counter()
    scores = swap.replay(net,ds[0],data["donors"],native)
    dt.sync(device)
    seconds = time.perf_counter()-start
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,scores=scores,native=native,
                            **{k:data[k] for k in ("ids","gold","groups","lengths","donors","points","kinds","modes")})
    swap.rank.write(out/"summary.json",dict(**meta,run_id=run_id,arm="V41A",seed=42,k=3,split="dev",
                    card=gpu,environment=info["environment"],exact_native=True,seconds=seconds,
                    peak_gib=dt.peak(device),scores_sha256=digest(out/"scores.npz")))
    print(out/"scores.npz",seconds,flush=True)


def effect(z,base,y,donor_gold,donor_pred):
    r = subset.comparison(z,base,y,donor_gold,donor_pred)
    p,q = base.argmax(1),z.argmax(1)
    delta = swap.diag.distribution(z)-swap.diag.distribution(base)
    vectors = dict(flip=(p!=q).astype(int),correct=(q==y).astype(int)-(p==y),
                   truth_p=delta[np.arange(len(y)),y])
    for key,target in (("gold",donor_gold),("pred",donor_pred)):
        vectors[key+"_in"] = ((p!=target)&(q==target)).astype(int)
        vectors[key+"_out"] = ((p==target)&(q!=target)).astype(int)
        vectors[key+"_p"] = delta[np.arange(len(y)),target]
    return r,vectors


def analyze(data,native,scores):
    """Use the same recipient, donor and stage in each model. Do not transfer vectors between models."""
    y = data["gold"]
    original = data["v3d"][:,2]
    swap.controls(scores,native)
    swap.controls(data["scores"],original)
    cohorts = subset.cohorts(data)
    donor = data["donors"][swap.KINDS.index("different")]
    agree = original.argmax(1)[donor]==native.argmax(1)[donor]
    cohorts.update({name+"_agree":mask&agree for name,mask in cohorts.items() if (mask&agree).any()})
    result = {}
    for cohort,keep in cohorts.items():
        groups = data["groups"][keep]
        rows,columns,entries = [],[],[]
        for i,point in enumerate(swap.POINTS):
            for j,kind in enumerate(swap.KINDS):
                if cohort.endswith("_agree") and kind!="different":
                    continue
                ix = data["donors"][j,keep]
                for k,mode in enumerate(swap.MODES):
                    if cohort.endswith("_agree") and mode=="mean":
                        continue
                    for control in (("native","self_mean") if mode=="mean" else ("native",)):
                        row = dict(point=point,kind=kind,mode=mode,control=control,paired={})
                        vectors = {}
                        for arm,ref,swaps in (("V3D",original,data["scores"]),("V41A",native,scores)):
                            base = ref[keep] if control=="native" else swaps[i,0,k,keep]
                            row[arm],vectors[arm] = effect(swaps[i,j,k,keep],base,y[keep],y[ix],ref.argmax(1)[ix])
                        for key,v in vectors["V41A"].items():
                            d = v-vectors["V3D"][key]
                            diff = dict(delta_pp=float(100*d.mean()))
                            if not key.endswith("_p"):
                                diff["net"] = int(d.sum())
                            row["paired"][key] = diff
                            if kind=="different" and mode!="mean":
                                columns.append(d)
                                entries.append(diff)
                        rows.append(row)
        for r,ci in zip(entries,swap.bootstrap(groups,columns),strict=True):
            r["ci95_pp"] = (ci*100).round(6).tolist()
        result[cohort] = dict(n=int(keep.sum()),stems=len(set(groups)),rows=rows,
                              original_correct=int((original[keep].argmax(1)==y[keep]).sum()),
                              auxiliary_correct=int((native[keep].argmax(1)==y[keep]).sum()),
                              different_donor_prediction_matches=int((agree&keep).sum()))
    return result


def render(result):
    lines = ["# V4-1A · 辅助监督前后的隐式交换", "",
             "开发集，种子 42，K3 原生读出。沿用 latent_swap01 的全部配对。每个模型只在自身内部交换，"
             "预测不调用辅助分类器。输入、自换及末层后负对照按 V4-0B 核验。"
             "均值广播额外对照同题均值。完整 72 项与均值对照在 summary.json。", "",
             "full 为全量，exact 要求三种跨题供体均与受体严格等长。两组有重叠。后缀 _agree 进一步要求两模型在异标签供体上原预测相同。"
             "下表仅看异标签供体，direct 整块替换，norm 逐行匹配范数。V3D、V41A 各相对各自原生结果，"
             "差值为后者减前者。对受体题干成组同步重抽 10,000 次（62194），固定供体，未校正多重比较。"
             "这些事后干预不能独立证明泛化或逻辑推理收益。",""]
    for name,s in result.items():
        lines.extend([f"## {name} · {s['n']} 题","",
                      f"原生 V3D 正确 {s['original_correct']}，V41A 正确 {s['auxiliary_correct']}。"
                      f"异标签供体的两模型原生预测相同 {s['different_donor_prediction_matches']} 题。"
                      "供体真值是固定方向。供体预测指各模型交换前在供体上的原生选择，可能不同。",""])
        focus = [r for r in s["rows"] if r["kind"]=="different" and r["mode"] in ("direct","norm")]
        lines.extend(["|点|方式|V3D换答|V41A换答|换答率差pp|95%区间|V3D净增|V41A净增|准确率效应差pp|95%区间|",
                      "|"+"---|"*10])
        for row in focus:
            a,b = row["V3D"],row["V41A"]
            f,c = row["paired"]["flip"],row["paired"]["correct"]
            lines.append(f"|{row['point']}|{row['mode']}|{a['changed']}|{b['changed']}|{f['delta_pp']:+.4f}|"
                         f"{f['ci95_pp']}|{a['net']:+d}|{b['net']:+d}|{c['delta_pp']:+.4f}|{c['ci95_pp']}|")
        for target,key,label in (("donor","gold","供体真值"),("donor_pred","pred","供体原生预测")):
            lines.extend(["","### 转向"+label,"",
                          "|点|方式|V3D转入/出|V41A转入/出|转入率差pp|95%区间|V3D概率变化pp|V41A概率变化pp|概率效应差pp|95%区间|",
                          "|"+"---|"*10])
            for row in focus:
                a,b = row["V3D"][target],row["V41A"][target]
                f,p = row["paired"][key+"_in"],row["paired"][key+"_p"]
                lines.append(f"|{row['point']}|{row['mode']}|{a['toward']}/{a['away']}|{b['toward']}/{b['away']}|"
                             f"{f['delta_pp']:+.4f}|{f['ci95_pp']}|{100*a['delta']:+.5f}|{100*b['delta']:+.5f}|"
                             f"{p['delta_pp']:+.5f}|{p['ci95_pp']}|")
        lines.extend(["","转入与转出均按全组题数作分母，分母包含原本已选目标的题。概率变化取四选项 softmax 的目标项。",""])
    return "\n".join(lines)


def report(run_id,out,folder):
    data,native,cfg,_,meta = inputs()
    record = read(out/"summary.json")
    match(record,**meta,run_id=run_id,arm="V41A",seed=42,k=3,split="dev",exact_native=True,
          scores_sha256=digest(out/"scores.npz"))
    gpu = record["card"]
    check(gpu["physical_index"] in (4,5,6,7),"Unauthorized timing card")
    match(record["environment"],visible_devices_env=gpu["uuid"])
    check(swap.rank.report._environment(record["environment"])==swap.rank.report._environment(cfg["environment"]),
          "Environment drift")
    with np.load(out/"scores.npz",allow_pickle=False) as f:
        for key in ("ids","gold","groups","lengths","donors","points","kinds","modes"):
            check(np.array_equal(f[key],data[key]),"Changed "+key)
        check(np.array_equal(f["native"],native),"Native scores changed")
        result = analyze(data,native,f["scores"])
    print(mechanism.probe.publish(folder,dict(metadata=record,results=result),render(result),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--report",action="store_true")
    args = p.parse_args()
    out = dt.tr.run_dir(args.run_id,"V41A",42)
    folder = out.parents[1]/"reports/dev42"
    check(args.run_id not in (TRAIN,DONORS,"reference","latent_token01") and out.resolve()==out and
          folder.resolve()==folder and not folder.exists(),"Unsafe or existing destination")
    if args.report:
        report(args.run_id,out,folder)
    else:
        check(not out.exists(),"Existing diagnostic")
        run(args.run_id,out)
