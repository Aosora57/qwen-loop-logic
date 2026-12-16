"""CPU-only V4-0B sensitivity analysis using existing swaps. No re-pairing or new forward."""
import argparse
import csv
import os
from pathlib import Path
import sys

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_swap as swap
from verify_decision import INDEX, check, read, match, digest


def load(run_id):
    folder = swap.dt.tr.run_dir(run_id,"V3D",42)
    check(folder.resolve()==folder,"Unexpected source path")
    meta = read(folder/"summary.json")
    _,cfg,_,files,original = swap.archive()
    match(meta,run_id=run_id,source_run="latent_token01",arm="V3D",seed=42,k=3,split="dev",
          n=1562,exact_native=True,files=files,index_sha256=digest(INDEX),scripts=swap.hashes(),
          scores_sha256=digest(folder/"scores.npz"))
    gpu = meta["card"]
    check(swap.diag.replay.audit.CARDS[gpu["uuid"]]==gpu["physical_index"] in (3,4),"Unexpected GPU")
    match(meta["environment"],visible_devices_env=gpu["uuid"])
    check(swap.rank.report._environment(meta["environment"])==swap.rank.report._environment(cfg["environment"]),
          "Runtime mismatch")
    with np.load(folder/"scores.npz",allow_pickle=False) as f:
        data = dict(f)
    for key,v in dict(original,points=swap.POINTS,kinds=swap.KINDS,modes=swap.MODES).items():
        check(np.array_equal(data[key],v),"Input mismatch "+key)
    lengths = data["lengths"]
    check(lengths.shape==(1562,) and lengths.sum()==323547 and (lengths>9).all(),"Dev lengths")
    check(np.array_equal(data["donors"],swap.pairs(lengths,data["groups"],data["gold"])),"Donor mismatch")
    swap.controls(data["scores"],data["v3d"][:,2])
    return data,dict(source=meta,summary_sha256=digest(folder/"summary.json"),script_sha256=digest(Path(__file__)))


def cohorts(a):
    lengths,donors = a["lengths"],a["donors"]
    return {"full":np.ones(len(lengths),bool),"exact":(lengths[donors[1:]]==lengths[None,:]).all(0)}


def comparison(z, ref, y, donor_gold, donor_pred):
    r = swap.shifts(z,ref,y,donor_gold)
    r["donor_pred"] = swap.shifts(z,ref,y,donor_pred)["donor"]
    prev, pred = ref.argmax(1), z.argmax(1)
    for target,name in ((donor_gold,"donor"),(donor_pred,"donor_pred")):
        m = r[name]
        m.update(eligible_toward=int((prev!=target).sum()),eligible_away=int((prev==target).sum()),
                 net=m["toward"]-m["away"])
    r.update(swap.compare(pred==y,prev==y))
    return r


def summarize(a):
    gold,base,donors = a["gold"],a["v3d"][:,2],a["donors"]
    pre = base.argmax(1)
    right = pre==gold
    result = {}
    for name,mask in cohorts(a).items():
        check(mask.any(),"Empty cohort "+name)
        n = int(mask.sum())
        rows = []
        result[name] = dict(n=n,stems=len(set(a["groups"][mask])),correct=int(right[mask].sum()),
                            donor_counts={},rows=rows)
        for j,kind in enumerate(swap.KINDS[1:],1):
            targets = donors[j]
            result[name]["donor_counts"][kind] = dict(unique=len(set(targets[mask])),
                equal_length=int((a["lengths"][targets[mask]]==a["lengths"][mask]).sum()),
                correct=int(right[targets[mask]].sum()),same_prediction=int((pre[targets[mask]]==pre[mask]).sum()))
            sets = {"all":mask}
            if kind=="different":
                sets.update(recipient_correct=mask&right, donor_correct=mask&right[targets],
                            both_correct=mask&right&right[targets])
            for subset,keep in sets.items():
                if not keep.any():
                    continue
                ix = targets[keep]
                y = gold[keep]
                effects, columns, keys = [], [], []
                for i,point in enumerate(swap.POINTS):
                    for k,mode in enumerate(swap.MODES):
                        z = a["scores"][i,j,k,keep]
                        refs = {"native":base[keep]}
                        if mode=="mean":
                            refs["self_mean"] = a["scores"][i,0,k,keep]
                        for control,ref in refs.items():
                            r = comparison(z,ref,y,gold[ix],pre[ix])
                            r.update(subset=subset,n=len(y),point=point,kind=kind,mode=mode,control=control)
                            effects.append(r)
                            columns.append((z.argmax(1)==y).astype(int)-(ref.argmax(1)==y))
                            keys.append((r,"acc_ci95_pp",100))
                            if kind=="different":
                                d = swap.diag.distribution(z)-swap.diag.distribution(ref)
                                for key,t in (("donor",gold[ix]),("donor_pred",pre[ix])):
                                    columns.append(d[np.arange(len(y)),t])
                                    keys.append((r[key],"ci95",1))
                for bounds,(obj,key,mult) in zip(swap.bootstrap(a["groups"][keep],columns),keys,strict=True):
                    obj[key] = (bounds*mult).round(7).tolist()
                rows.extend(effects)
    return result


def text(report):
    result = report["results"]
    lines = ["# V4-0B · 三类供体共同等长的敏感性分析", "",
             "冻结 V3-D 种子 42 的开发集 K3。沿用既有供体和预测，未重抽、重拟合或执行新前向。"
             "exact 只保留 random、same 和 different 三个供体的原有效 token 数均等于受体的行。"
             "供体自身未必满足作为受体的筛选条件。全量与等长集有重叠，不能作为两次独立验证。", "",
             "|集合|受体|题干组|原正确|原准确率%|无标签等长|同标签等长|异标签等长|",
             "|"+"---|"*8]
    for name,s in result.items():
        lines.append(f"|{name}|{s['n']}|{s['stems']}|{s['correct']}|{100*s['correct']/s['n']:.3f}|"
                     + "|".join(str(v["equal_length"]) for v in s["donor_counts"].values())+"|")
    lines.extend(["", "## 异标签供体，原受体预测正确", "",
                  "供体真值和供体原生 K3 预测分别作为方向目标。转入表示参照未选、干预改选目标。"
                  "转出表示参照已选、干预不再选。原受体正确时，向异标签供体真值转入必为改错。"
                  "供体预测可能与受体真值相同。此处以原生受体作参照。", "",
                  "|点|方式|集|题数|翻转|转入供体真值|真值概率差|95%区间|转入供体预测|转出供体预测|预测概率差|",
                  "|"+"---|"*11])
    def interleaved():
        both = [(name,r) for name,s in result.items() for r in s["rows"]]
        yield from sorted(both,key=lambda t:(swap.KINDS.index(t[1]["kind"]),swap.POINTS.index(t[1]["point"]),
                                             t[1]["mode"],t[1]["control"]))
    for name,r in interleaved():
        if r["subset"]=="recipient_correct" and r["control"]=="native":
            d,p = r["donor"],r["donor_pred"]
            lines.append(f"|{r['point']}|{r['mode']}|{name}|{r['n']}|{r['changed']}|{d['toward']}|"
                         f"{d['delta']:+.7f}|{d['ci95']}|{p['toward']}|{p['away']}|{p['delta']:+.7f}|")
    lines.extend(["", "## 各供体、阶段和交换方式", "",
                  "direct 为直接替换，norm 匹配受体各行范数。mean 将供体八行均值广播，另列相对受体自身均值的对照。"
                  "KL 从参照到干预，单位为 nat。概率差均为干预减参照。"
                  "置信区间按受体题干配对重抽 10,000 次（62194），固定供体，不含供体复用与选轮不确定性。"
                  "供体原预测正确及双方原预测正确的异标签子集、转移分母、区间和错误重合另见 summary.json。", "",
                  "|供体|点|方式|参照|集|翻转|翻转%|改对|改错|准确率差pp|区间|相对logit变化|KL|受体真值Δp|供体真值Δp|转入/出真值|供体预测Δp|转入/出预测|",
                  "|"+"---|"*18])
    for name,r in interleaved():
        if r["subset"]=="all":
            d,p = r["donor"],r["donor_pred"]
            lines.append(f"|{r['kind']}|{r['point']}|{r['mode']}|{r['control']}|{name}|{r['changed']}|"
                         f"{100*r['flip_rate']:.4f}|{r['fixed']}|{r['spoiled']}|{r['pp']:+.4f}|{r['acc_ci95_pp']}|"
                         f"{r['relative_logits']:.5g}|{r['kl']:.5g}|{r['truth']['delta']:+.7f}|"
                         f"{d['delta']:+.7f}|{d['toward']}/{d['away']}|{p['delta']:+.7f}|{p['toward']}/{p['away']}|")
    return "\n".join(lines)+"\n"


def run(run_id):
    out = swap.dt.tr.run_dir(run_id,"V3D",42).parents[1]/"reports/dev42_equal"
    check(out.resolve()==out and not out.exists(),"Unsafe or existing report")
    a,meta = load(run_id)
    result = dict(metadata=meta,results=summarize(a))
    body = text(result)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"report.md").open("x",encoding="utf8") as f:
        f.write(body)
    with (out/"membership.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","length","exact","gold","native","random_id","same_id","different_id",
                    "different_gold","different_prediction"])
        ids,y,pre = a["ids"],a["gold"],a["v3d"][:,2].argmax(1)
        for i,keep in enumerate(cohorts(a)["exact"]):
            d = a["donors"][3,i]
            w.writerow([ids[i],a["lengths"][i],int(keep),"ABCD"[y[i]],"ABCD"[pre[i]],
                        *ids[a["donors"][1:,i]],"ABCD"[y[d]],"ABCD"[pre[d]]])
    result.update(output_sha256={name:digest(out/name) for name in ("membership.csv","report.md")})
    swap.rank.write(out/"summary.json",result)
    print(out/"report.md",result["results"]["exact"]["n"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="latent_swap01")
    run(**vars(parser.parse_args()))
