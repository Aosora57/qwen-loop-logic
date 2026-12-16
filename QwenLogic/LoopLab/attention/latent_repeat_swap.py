"""V42B seed replication of frozen R1–7 swaps. Dev K3 only."""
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
import latent_last_swap as s
import latent_repeat_report as rep
from verify_decision import check,read,digest,match

SOURCE,ANCHOR = "latent_repeat01","latent_lswap01"
ANCHOR_SHA = "80f91fdc3d31bc33121dfbaff12ee8a45ca144cb5d54d731adf4b67666fd9772"
ARM,dt = s.ARM,s.dt
COMMON = ("ids","groups","gold","lengths","donors","points","kinds","modes")
PRIMARY = ("after18","different","direct")
SETS = ((42,),(43,),(44,),(43,44),(42,43,44))


def common(data):
    return {k:data[k] for k in COMMON}


def load_scores(folder,run,seed,cfg,base,stamp):
    check(all((folder/k).resolve()==folder/k for k in ("scores.npz","summary.json")),"Unsafe source")
    meta = read(folder/"summary.json")
    match(meta,**stamp,run_id=run,arm=ARM,seed=seed,k=3,split="dev",n=1562,exact_native=True,
          scores_sha256=digest(folder/"scores.npz"))
    check(meta["card"]["physical_index"] in (4,5,6,7),"Invalid replay GPU")
    rep.audit.verify_card(dict(meta["environment"],physical_card=meta["card"]))
    check(s.rank.report._environment(meta["environment"])==s.rank.report._environment(cfg["environment"]),
          "Replay environment mismatch")
    with np.load(folder/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for key,v in base.items():
        check(np.array_equal(data[key],v),"Replay mismatch "+key)
    s.controls(data["scores"],data["native"])
    return data,dict(meta,summary_sha256=digest(folder/"summary.json"))


def anchor():
    folder = dt.tr.run_dir(ANCHOR,ARM,42)
    check(digest(folder/"summary.json")==ANCHOR_SHA,"Unrecognized seed-42 swap archive")
    _,cfg,_,base,stamp = s.inventory()
    return load_scores(folder,ANCHOR,42,cfg,base,stamp)


def provenance(rec):
    match(rec,arm=ARM,run_id=SOURCE)
    policy = HERE.parents[1]/"RecurStudy"
    return dict(source_run=SOURCE,source_hashes=rec["sha256"],chosen=rec["chosen"],
                dispatch_sha256={k:v["sha256"] for k,v in rec["dispatch"].items()},
                anchor=ANCHOR,anchor_sha256=ANCHOR_SHA,backend="native_sdpa",replaced=list(range(1,8)),
                index_sha256=digest(rep.INDEX),code_sha256=digest(Path(__file__)),audit_sha256=digest(Path(rep.__file__)),
                launcher_sha256=digest(policy/"run_on_card.py"),policy_sha256=digest(policy/"gpu_policy.py"))


def run(run_id,seed,out):
    gpu = s.dispatch.card()
    rep.audit.verify_card(dict(physical_card=gpu,visible_devices_env=os.environ["CUDA_VISIBLE_DEVICES"]))
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    device = torch.device("cuda")
    check(torch.cuda.device_count()==1 and gpu["physical_index"] in (4,5,6,7),"One authorized GPU required")
    old,_ = anchor()
    cfg,rec,z = rep.verified(seed,SOURCE)
    match(rec,seed=seed)
    stamp = provenance(rec)
    base = dict(common(old),native=z[:,2])
    folder = dt.tr.run_dir(SOURCE,ARM,seed)
    info = s.dispatch.train.provenance(device,s.dispatch.train.ARMS[ARM])
    dt._check_provenance(cfg,info)
    match(info["environment"],visible_devices_env=gpu["uuid"])
    tok,backbone = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = s.dispatch.train.UtilModel(backbone,ARM,seed).to(device)
    dt.reload_model(net,folder/"best.pt").requires_grad_(False)
    match(rec["initialization"],sha256=s.dispatch.train.tensor_sha(net.initial_tokens))
    match(rec["history"][rec["chosen"]-1]["tokens"],sha256=s.dispatch.train.tensor_sha(net.reasoning_tokens))
    check(net.base.config._attn_implementation=="sdpa" and net.spec["readout"]=="last_lm","Wrong head")
    rows = s.diag.replay.dev_rows()
    dt.check_dev(rows)
    ds = dt.make_batches(rows,tok,device)
    s.diag.lm.validate_batches(ds)
    check(len(ds[0])==36 and ds[2]==323547 and sum(x.numel() for x,_,_ in ds[0])==328887,"Batch drift")
    for _,pos,ix in ds[0]:
        check(np.array_equal(base["lengths"][ix.cpu().numpy()],pos[:,-1].cpu().numpy()+1),"Length mismatch")
    dt.sync(device,reset=True)
    start = time.perf_counter()
    scores = s.replay(net,ds[0],base["donors"],base["native"])
    dt.sync(device)
    elapsed = time.perf_counter()-start
    out.mkdir(parents=True,exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**base,scores=scores)
    s.rank.write(out/"summary.json",dict(**stamp,run_id=run_id,arm=ARM,seed=seed,k=3,split="dev",n=len(rows),
                 card=gpu,environment=info["environment"],seconds=elapsed,peak_gib=dt.peak(device),
                 exact_native=True,scores_sha256=digest(out/"scores.npz")))
    print(out,elapsed,flush=True)


def analyze(data):
    """First average each recipient's contrasts over seeds, then resample stems jointly."""
    ref = data[42]
    for d in data.values():
        for k in COMMON:
            check(np.array_equal(d[k],ref[k]),"Seed alignment "+k)
        s.controls(d["scores"],d["native"])
    y = ref["gold"]
    result = {}
    for name,keep in s.subset.cohorts(ref).items():
        groups = ref["groups"][keep]
        rows,columns,entries = [],[],[]
        for i,point in enumerate(s.POINTS):
            for j,kind in enumerate(s.swap.KINDS):
                donor = ref["donors"][j,keep]
                for k,mode in enumerate(s.MODES):
                    records,vectors = {},{}
                    for seed,d in data.items():
                        z = d["scores"][i,j,k,keep]
                        a = d["native"]
                        r,v = s.aux.effect(z,a[keep],y[keep],y[donor],a.argmax(1)[donor])
                        r.update(native=int((a[keep].argmax(1)==y[keep]).sum()),
                                 correct=int((z.argmax(1)==y[keep]).sum()))
                        v.update(gold_net=v["gold_in"]-v["gold_out"],pred_net=v["pred_in"]-v["pred_out"])
                        records[seed],vectors[seed] = r,v
                    for seeds in SETS:
                        def average(key):
                            return float(np.mean([records[seed][key] for seed in seeds]))
                        row = dict(point=point,kind=kind,mode=mode,seeds=list(seeds),
                                   primary=name=="full" and (point,kind,mode)==PRIMARY,
                                   **{key:average(key) for key in ("native","correct","net","fixed","spoiled","changed","kl")},
                                   effect={})
                        for key in vectors[42]:
                            delta = np.mean([vectors[seed][key] for seed in seeds],axis=0)
                            entry = row["effect"][key] = dict(pp=float(100*delta.mean()))
                            if not key.endswith("_p"):
                                entry["count"] = float(delta.sum())
                            if point=="after18" or (kind=="different" and mode=="direct"):
                                columns.append(delta)
                                entries.append(entry)
                        rows.append(row)
        for ent,ci in zip(entries,s.swap.bootstrap(groups,columns),strict=True):
            ent["ci95_pp"] = (100*ci).round(6).tolist()
        result[name] = dict(n=int(keep.sum()),stems=len(set(groups)),rows=rows)
    return result


def render(result):
    lines = ["# V42B · R1–7 交换复验","",
             "锁定主比较为全量开发集、零基第 18 层后、异标签供体、直接交换。"
             "以 43、44 的平均为复验，42 用于提出假设，三种子合并仅供描述。"
             "原生 K3、自换及末层后交换均逐值核验。保留受体 R8、其他行和位置编码。","",
             "各项相对同种子原生读出。净转入率为转入供体真值数减转出数后除以全部受体数。"
             "多种子的题数取均值，先按题平均种子效应，再按受体题干同步重抽 10,000 次（62194）。"
             "95% 区间以百分点计，固定供体，不含训练随机性，未校正多重比较。"
             "供体标签仅用于离线诊断，交换可能引入分布偏移，不能单独证明推理分工。",""]
    for label,name in (("主比较","full"),("严格等长敏感性（三类跨题供体均等长）","exact")):
        a = result[name]
        lines += [f"## {label} · {a['n']} 题","",
                  "|种子|原生正确|交换正确|改对|改错|换答|准确率差pp|95%区间|转入|转出|净转入率pp|95%区间|供体ΔP pp|受体ΔP pp|KL|",
                  "|"+"---|"*15]
        for r in a["rows"]:
            if (r["point"],r["kind"],r["mode"])!=PRIMARY:
                continue
            e = r["effect"]
            c,g = e["correct"],e["gold_net"]
            lines.append(f"|{'/'.join(map(str,r['seeds']))}|{r['native']:.2f}|{r['correct']:.2f}|{r['fixed']:.2f}|"
                         f"{r['spoiled']:.2f}|{r['changed']:.2f}|{c['pp']:+.4f}|{c['ci95_pp']}|"
                         f"{e['gold_in']['count']:.2f}|{e['gold_out']['count']:.2f}|{g['pp']:+.4f}|{g['ci95_pp']}|"
                         f"{e['gold_p']['pp']:+.4f}|{e['truth_p']['pp']:+.4f}|{r['kl']:.6g}|")
        lines += ["","敏感性及定位。norm 逐行匹配受体范数，same 为同标签供体。供体原预测取同种子交换前的预测。"
                  "完整 40 项对照见 JSON。","",
                  "|种子|位置|供体|方式|准确率差pp|95%区间|换答率%|净转入率pp|95%区间|向供体原预测净转入pp|","|"+"---|"*10]
        for r in a["rows"]:
            if r["point"]=="after18":
                if r["kind"]=="self" or (r["kind"]=="different" and r["mode"]=="direct"):
                    continue
            elif r["kind"]!="different" or r["mode"]!="direct" or r["seeds"]!=[43,44]:
                continue
            e = r["effect"]
            c,g = e["correct"],e["gold_net"]
            lines.append(f"|{'/'.join(map(str,r['seeds']))}|{r['point']}|{r['kind']}|{r['mode']}|"
                         f"{c['pp']:+.4f}|{c['ci95_pp']}|{e['flip']['pp']:.4f}|{g['pp']:+.4f}|{g['ci95_pp']}|"
                         f"{e['pred_net']['pp']:+.4f}|")
        lines.append("")
    return "\n".join(lines)


def checked(run_id="latent_rswap01"):
    old,original = anchor()
    rows,z,refs,_ = rep.load(SOURCE)
    check(np.array_equal([r["example_id"] for r in rows],old["ids"]) and
          np.array_equal([r["answer"] for r in rows],old["gold"]) and
          np.array_equal([r["stem_group"] for r in rows],old["groups"]) and
          np.array_equal(z[0,1,:,2],old["native"]),"Anchor dev mismatch")
    data,metadata = {42:old},{"42":original}
    for i,seed in enumerate((43,44),1):
        rec = refs[ARM][i]
        match(rec,seed=seed)
        cfg = read(dt.tr.run_dir(SOURCE,ARM,seed)/"config.json")
        base = dict(common(old),native=z[i,1,:,2])
        data[seed],metadata[str(seed)] = load_scores(dt.tr.run_dir(run_id,ARM,seed),run_id,seed,cfg,base,provenance(rec))
    return data,metadata


def report(run_id,folder):
    data,metadata = checked(run_id)
    results = analyze(data)
    summary = dict(metadata=metadata,primary=dict(cohort="full",condition=PRIMARY,seeds=[43,44],
                   metrics=["correct","gold_net"]),cohorts=results,audit_sha256=digest(Path(rep.__file__)))
    print(s.route.probe.publish(folder,summary,render(results),{}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_rswap01")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--report",action="store_true")
    m.add_argument("--seed",type=int,choices=(43,44))
    args = p.parse_args()
    out = dt.tr.run_dir(args.run_id,ARM,args.seed or 43)
    folder = out.parents[1]/"reports/dev42-44"
    check(args.run_id not in (SOURCE,ANCHOR,s.route.SOURCE,s.aux.DONORS,"reference") and
          out.resolve()==out and folder.resolve()==folder and not folder.exists(),"Unsafe or existing destination")
    if args.report:
        report(args.run_id,folder)
    else:
        check(not out.exists(),"Replay already exists")
        run(args.run_id,args.seed,out)
