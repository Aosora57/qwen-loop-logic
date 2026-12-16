"""V4-0. Fit train-only ridge probes to frozen seed-42 features, then score on dev."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time

if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
import rank_audit as rank
from verify_decision import ROOT, check, digest, match, read

ARMS = ("C","B","D","D2","LR5")
GRID = (.001,.01,.1,1.,10.,100.)
SEED = 62194
SHUFFLE = 62195
PROJECTION = 62196
DRAWS = 10000
TEXT = ("question","optionA","optionB","optionC","optionD","answer","text_last")
JOINT = "answer+latent"


def partition(groups):
    """Never exchange labels between the inner training and validation folds."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    check(len(unique)>=2,"Too few training stems")
    chosen = np.random.default_rng(SEED).permutation(unique)[:max(1,round(.2*len(unique)))]
    val = np.isin(groups,chosen)
    shuffle = np.arange(len(val))
    rng = np.random.default_rng(SHUFFLE)
    for mask in (val,~val):
        shuffle[mask] = rng.permutation(shuffle[mask])
    return val,shuffle


def projection(width):
    g = torch.Generator(device="cpu").manual_seed(PROJECTION)
    return torch.randn((8*width,width),generator=g,dtype=torch.float32)/width**.5


def features(h,proj):
    """Pool in FP32 before standardization. All joint designs have exactly twice the width."""
    check(h.ndim==3 and h.shape[1] in (7,15) and h.device.type=="cpu","Unexpected feature layout")
    x = h.float()
    check(torch.isfinite(x).all(),"Nonfinite features")
    check(torch.equal(x[:,4],x[:,6]),"Option D and final pre-suffix position differ")
    for i,key in enumerate(TEXT):
        yield key,x[:,i]
    options = x[:,1:5].mean(1)
    answer = x[:,5]
    yield "options",options
    yield "answer+text",torch.cat((answer,options),1)
    yield "answer+answer",torch.cat((answer,answer),1)
    if x.shape[1]==15:
        z = x[:,7:]
        for j in range(8):
            yield f"latent{j+1}",z[:,j]
        pooled = z.mean(1)
        yield "latent",pooled
        yield "concat",z.flatten(1)@proj
        yield JOINT,torch.cat((answer,pooled),1)


def moments(x,y):
    """Centered sufficient statistics, with an unpenalized intercept."""
    a,b = x.mean(0),y.mean(0)
    x,y = x-a,y-b
    return len(x),a,b,x.T@x,x.T@y


def merge(left,right):
    n,a,b,xx,xy = left
    m,c,d,zz,zy = right
    r = m/(n+m)
    dx,dy = c-a,d-b
    return (n+m,a+r*dx,b+r*dy,xx+zz+n*r*torch.outer(dx,dx),xy+zy+n*r*torch.outer(dx,dy))


def ridge(stats,lam):
    """Solve in raw coordinates. Penalizing with n * population variance equals z-scoring."""
    n,mu,center,xx,xy = stats
    diag = xx.diagonal()
    penalty = torch.where(diag>0,diag,torch.full_like(diag,n))
    system = xx.clone()
    system.diagonal().add_(penalty,alpha=lam)
    weights = torch.cholesky_solve(xy,torch.linalg.cholesky(system))
    return weights,center-mu@weights


def choose(grid):
    return max(grid,key=lambda r:(r["correct"],-r["sse_per_item"],r["lambda"]))


def fit(x,targets,validation):
    """Two right-hand-side blocks share the design but choose their own regularization."""
    xv,yv = x[validation].double(),targets[validation]
    inner = moments(x[~validation].double(),targets[~validation])
    grids = [[],[]]
    for lam in GRID:
        w,b = ridge(inner,lam)
        pred = (xv@w+b).reshape(-1,2,4)
        actual = yv.reshape(-1,2,4)
        hits = (pred.argmax(2)==actual.argmax(2)).sum(0)
        errors = (pred-actual).square().sum((0,2))/len(xv)
        for j,grid in enumerate(grids):
            grid.append(dict(correct=int(hits[j]),sse_per_item=float(errors[j]),**{"lambda":lam}))
    # Only now include the held-out training stems, including in the feature scales.
    full = merge(inner,moments(xv,yv))
    used = {}
    for j,grid in enumerate(grids):
        best = choose(grid)
        lam = best["lambda"]
        if lam not in used:
            used[lam] = ridge(full,lam)
        w,b = used[lam]
        ix = slice(j*4,j*4+4)
        yield (w[:,ix].clone(),b[ix].clone()),dict(width=x.size(1),grid=grid,selected=best)


def axis(data):
    ids = np.asarray(data["ids"])
    y,groups = data["gold"].numpy(),data["stem_group"].numpy()
    check(ids.shape==groups.shape==y.shape==(len(ids),)
          and np.isin(y,range(4)).all(),"Invalid row metadata")
    return dict(row=np.arange(len(ids)),ids=ids,gold=y,stem_group=groups)


@torch.no_grad()
def fit_all(train,proj):
    split = axis(train)
    val,perm = partition(split["stem_group"])
    split.update(inner_validation=val,negative_source=perm)
    y = torch.eye(4,dtype=torch.float64)[train["gold"]]
    targets = torch.cat((y,y[perm]),1)
    models,selection = {},{}
    for stage in train["stages"]:
        start = time.perf_counter()
        for key,x in features(train[stage],proj):
            # The exact suffix offsets make these two text positions identical.
            if key=="text_last":
                for prefix in ("","shuffle/"):
                    ref = f"{prefix}{stage}/optionD"
                    alias = f"{prefix}{stage}/{key}"
                    models[alias],selection[alias] = models[ref],selection[ref]
                continue
            for prefix,(model,record) in zip(("","shuffle/"),fit(x,targets,torch.from_numpy(val)),strict=True):
                name = f"{prefix}{stage}/{key}"
                models[name],selection[name] = model,record
        print("fitted",stage,"seconds",round(time.perf_counter()-start,2),flush=True)
    return split,models,selection


@torch.no_grad()
def predict_all(dev,proj,models):
    values = {}
    native = dev["all_logits"].numpy()
    check(native.shape in ((len(dev["ids"]),1,4),(len(dev["ids"]),3,4))
          and np.array_equal(native[:,-1],dev["logits"].numpy()),"Native score mismatch")
    for j in range(native.shape[1]):
        values[f"LM/K{j+1}"] = native[:,j]
    values["LM/last"] = dev["last_logits"].numpy()
    for stage in dev["stages"]:
        for key,x in features(dev[stage],proj):
            for prefix in ("","shuffle/"):
                name = f"{prefix}{stage}/{key}"
                w,b = models[name]
                values[name] = (x.double()@w+b).numpy()
    check(set(models)=={k for k in values if not k.startswith("LM/")},"Feature mismatch")
    return values


def intervals(differences,groups):
    """One common cluster draw for every contrast. Resample question denominators as well."""
    _,inv,sizes = np.unique(groups,return_inverse=True,return_counts=True)
    total = np.zeros((len(sizes),len(differences)))
    np.add.at(total,inv,np.stack(differences,axis=1))
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS,len(differences)))
    for i in range(0,DRAWS,125):
        draws = rng.choice(len(sizes),size=(min(125,DRAWS-i),len(sizes)),replace=True)
        counts = np.zeros(draws.shape)
        np.add.at(counts,(np.arange(len(draws))[:,None],draws),1.)
        samples[i:i+len(draws)] = 100*np.einsum("ij,jk->ik",counts,total)/sizes[draws].sum(1)[:,None]
    return np.percentile(samples,[2.5,97.5],axis=0).T.round(4).tolist()


def compare(values,gold,groups,pairs):
    results,diffs = [],[]
    for left,right in pairs:
        x,y = values[left].argmax(1),values[right].argmax(1)
        a,b = x==gold,y==gold
        net = a.astype(int)-b
        diffs.append(net)
        union = int((~a|~b).sum())
        results.append(dict(left=left,right=right,net=int(net.sum()),delta_pp=float(100*net.mean()),
                            fixed=int((a&~b).sum()),spoiled=int((~a&b).sum()),changed=int((x!=y).sum()),
                            error_jaccard=float((~a&~b).sum()/union) if union else None))
    for row,ci in zip(results,intervals(diffs,groups),strict=True):
        row["ci95"] = ci
    return results


def statistics(values,gold):
    result = {}
    for key,z in values.items():
        m = rank.metrics(rank.rank_scores(z,gold))
        result[key] = {k:m[k] for k in ("top1","top2","nll","brier","ece10","n")}
        result[key].update(correct=m["rank_counts"][0],sse_per_item=float(((z-np.eye(4)[gold])**2).sum()/len(gold)))
    return result


def contrasts(stages,latent):
    pairs = []
    for j,stage in enumerate(stages):
        keys = [("answer+text","answer"),("answer+answer","answer")]
        if latent:
            keys = [(JOINT,"answer"),(JOINT,"answer+text"),(JOINT,"answer+answer"),
                    ("latent","options"),("latent","text_last"),("latent","answer"),
                    ("concat","latent"),("latent","latent8")]+keys
        pairs.extend((stage+"/"+a,stage+"/"+b) for a,b in keys)
        if j:
            for name in (["answer","options","latent","concat",JOINT] if latent else ["answer","options"]):
                pairs.append((stage+"/"+name,stages[j-1]+"/"+name))
    return pairs


def table(rows):
    lines = ["|左侧−右侧|差 pp|95% 区间|改对|改错|净增|换答|错误集合 Jaccard|",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        jac = row["error_jaccard"]
        lines.append(f"|{row['left']} − {row['right']}|{row['delta_pp']:+.4f}|{row['ci95']}|"
                     f"{row['fixed']}|{row['spoiled']}|{row['net']:+d}|{row['changed']}|"
                     f"{round(jac,5) if jac is not None else '—'}|")
    return lines


NOTE = ("按题干组同步有放回重采样 10,000 次，随机种子 62194。改对和改错以右侧为参照。"
        "区间不包括训练随机性，未校正多重比较。主干已在同一训练集训练，并在同一开发集选轮。"
        "内部划分只用于探针正则选择，结果仅供机制探索。线性可解码性本身无法证明主干使用了这些信息。")


def render(s):
    m = s["metrics"]
    lines = [f"# V4-0 · {s['arm']} 冻结表示的线性探针", "",
             f"种子 42。训练 {s['train_n']} 题，按规范化题干分组后内部验证 {s['val_n']} 题，"
             f"开发 {s['dev_n']} 题、{s['dev_groups']} 组。{NOTE}",""]
    if s["arm"]=="D":
        a,b = s["primary"]
        lines += [f"主比较用后置层末的答案位加隐式均值。相对答案位净增 {a['net']:+d} 题，"
                  f"相对答案位加选项池化净增 {b['net']:+d} 题。"
                  +("两项点估计均为正，仍需结合区间和干预。" if min(a["net"],b["net"])>0 else
                     "未同时超过两项对照，缺少进一步融合读出的依据。"),"",*table(s["primary"]),""]
    lines += ["## 口径","",
              "训练题干用种子 62194 置乱，约 20% 组作内部验证。各维在拟合折上按总体标准差标准化，"
              "常量维度尺度取 1。目标为每题四类 one-hot 残差平方和的均值加 λ 乘权重平方和，截距不惩罚。"
              "按内部正确数较多、每题平方误差较小、λ 较大依次选择，在完整训练集重新拟合后才评估开发题。"
              "负对照在各折内部用种子 62195 置乱训练标签，单独选 λ，开发标签始终保留原序。","",
              "question、optionA–D、answer、text_last 分别为问题末、选项末、答案位及模板后缀前的普通文本末位。"
              "精确偏移下 optionD 和 text_last 重合，复用同一个探针，不能视作两份证据。"
              "options 和联合头的 text 取四个选项末位均值。latent 为八行均值，concat 将八行顺序拼接后用固定高斯矩阵"
              "压缩到 1024 维，种子 62196。联合头拼接两路共 2048 维，答案重复对照含精确共线列。"
              "step 为各轮出口，post 为后置层末。","",
              "## 原生读出","",
              f"原生各预算均错 {s['all_wrong']} 题。LM/last 列出与答案位相同词表读出作用于"
              +("后缀前文本末位。" if s["arm"]=="C" else "最后一个隐式位置。"),"",
              "|读出|正确|准确率 %|Top2 %|NLL|Brier|ECE10|","|---|---:|---:|---:|---:|---:|---:|"]
    for key,v in m.items():
        if key.startswith("LM/"):
            lines.append(f"|{key}|{v['correct']}|{100*v['top1']:.4f}|{100*v['top2']:.4f}|"
                         f"{v['nll']:.5f}|{v['brier']:.5f}|{v['ece10']:.5f}|")
    lines += ["","## 探针表现","",
              "准确率按原始岭分数取最大值。NLL、Brier、ECE10 由分数直接经温度 1 的 softmax 计算，"
              "仅作描述，尺度与原生头不同。平方误差用未经 softmax 的分数。负对照的全套指标及各候选内部得分见 JSON。",""]
    for stage in s["stages"]:
        lines += ["### "+stage,"","|位置|λ|内部正确|开发正确|准确率 %|Top2 %|平方误差|NLL|Brier|ECE10|置乱 %|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name,sel in s["selection"].items():
            if not name.startswith(stage+"/"):
                continue
            v,best = m[name],sel["selected"]
            lines.append(f"|{name.split('/')[1]}|{best['lambda']}|{best['correct']}|{v['correct']}|"
                         f"{100*v['top1']:.4f}|{100*v['top2']:.4f}|{v['sse_per_item']:.5f}|"
                         f"{v['nll']:.5f}|{v['brier']:.5f}|{v['ece10']:.5f}|{100*m['shuffle/'+name]['top1']:.4f}|")
        lines.append("")
    lines += ["## 同阶段与跨阶段配对","",*table(s["pairs"])]
    return "\n".join(lines)+"\n"


def output(run,arm):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",run) and arm in (*ARMS,"ALL"),"Bad run or arm")
    folder = ROOT/run
    out = folder/"reports"/"probe42" if arm=="ALL" else folder/arm/"s42"/"probe"
    check(out.resolve()==out,"Unsafe output")
    if out.exists():
        raise FileExistsError(out)
    return out


def publish(out,summary,text,archives):
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp)/"draft"
        draft.mkdir()
        for name,content in archives.items():
            np.savez_compressed(draft/name,**content)
        (draft/"report.md").write_text(text,encoding="utf8")
        summary["files"] = {p.name:digest(p) for p in draft.iterdir()}
        rank.write(draft/"summary.json",summary)
        if out.exists():
            raise FileExistsError(out)
        draft.rename(out)
    return out/"report.md"


def protocol():
    return dict(seed=42,grid=list(GRID),partition_seed=SEED,validation_group_fraction=.2,
                shuffle_seed=SHUFFLE,projection_seed=PROJECTION,bootstrap_seed=SEED,draws=DRAWS,
                fit="float64, centered, population SD, unpenalized intercept",
                selection="max correct, min SSE/n, max lambda",probabilities="softmax raw scores T=1",
                code={name:digest(HERE/name) for name in ("latent_probe.py","rank_audit.py","verify_decision.py")})


def analyze(run,arm,folder,load_features):
    start = time.perf_counter()
    source = read(folder/"summary.json")
    feature_hash = digest(folder/"summary.json")
    train = load_features(run,arm,"train")
    stages = train["stages"]
    proj = projection(train[stages[0]].shape[2])
    split,models,selection = fit_all(train,proj)
    del train
    train_seconds = time.perf_counter()-start
    dev = load_features(run,arm,"dev")
    check(dev["stages"]==stages and digest(folder/"summary.json")==feature_hash,"Feature inventory changed")
    axis_dev = axis(dev)
    values = predict_all(dev,proj,models)
    gold,groups = axis_dev["gold"],axis_dev["stem_group"]
    names = list(values)
    scores = np.stack(list(values.values()),axis=1)
    stats = statistics(values,gold)
    primary_keys = [(f"post/{JOINT}","post/"+k) for k in ("answer","answer+text")] if arm=="D" else []
    main = "LM/K1" if arm=="B" else "LM/K3"
    pairs = contrasts(stages,arm!="C")+[("LM/last",main),("post/answer",main)]
    if arm!="C":
        pairs.extend([("post/latent",main),(f"post/{JOINT}",main)])
    paired = compare(values,gold,groups,pairs)
    all_wrong = (dev["all_logits"].argmax(2)!=dev["gold"][:,None]).all(1).numpy()
    val = split["inner_validation"]
    summary = dict(run_id=run,arm=arm,protocol=protocol(),source=source["source"],
                   feature_summary_sha256=feature_hash,feature_files=source["files"],
                   extractor_sha256=source["script_sha256"],projection_sha256=hashlib.sha256(proj.numpy().tobytes()).hexdigest(),
                   train_n=len(val),train_groups=len(np.unique(split["stem_group"])),val_n=int(val.sum()),
                   val_groups=len(np.unique(split["stem_group"][val])),dev_n=len(gold),dev_groups=len(np.unique(groups)),
                   stages=stages,selection=selection,all_wrong=int(all_wrong.sum()),metrics=stats,pairs=paired,
                   primary=[r for r in paired if (r["left"],r["right"]) in primary_keys],
                   threads=torch.get_num_threads(),torch_version=str(torch.__version__),numpy_version=np.__version__,
                   load_fit_seconds=train_seconds,total_seconds=time.perf_counter()-start)
    archive = dict(**axis_dev,names=np.array(names),scores=scores,pred=scores.argmax(2),all_wrong=all_wrong)
    return summary,{"partition.npz":split,"predictions.npz":archive}


def aggregate(run,out):
    """Only combine complete, aligned, precomputed dev outputs. No training or new selection."""
    values,metadata,paired_inputs = {},{},{}
    for arm in ARMS:
        src = ROOT/run/arm/"s42"/"probe"
        check(src.resolve()==src,"Symlinked source")
        s = read(src/"summary.json")
        match(s,arm=arm,run_id=run,protocol=protocol(),feature_summary_sha256=digest(src.parent/"summary.json"))
        check(set(s["files"])=={"partition.npz","predictions.npz","report.md"},"Output inventory")
        for name,h in s["files"].items():
            check(digest(src/name)==h,"Probe output digest mismatch")
        metadata[arm] = dict(summary_sha256=digest(src/"summary.json"),source=s["source"],all_wrong=s["all_wrong"])
        with np.load(src/"partition.npz",allow_pickle=False) as train,np.load(src/"predictions.npz",allow_pickle=False) as dev:
            for file,data,keys in [("train",train,train.files),("dev",dev,("row","ids","gold","stem_group"))]:
                for key in keys:
                    x = data[key]
                    check(np.array_equal(paired_inputs.setdefault((file,key),x),x),"Unpaired probe rows")
            names,z = dev["names"].tolist(),dev["scores"]
            check(np.array_equal(z.argmax(2),dev["pred"]) and len(names)==len(set(names))==z.shape[1]
                  and np.isfinite(z).all(),"Bad probe archive")
            gold,groups = dev["gold"],dev["stem_group"]
            for i,name in enumerate(names):
                check(int((z[:,i].argmax(1)==gold).sum())==s["metrics"][name]["correct"],"Correct count mismatch")
                if not name.startswith("shuffle/"):
                    values[arm+"/"+name] = z[:,i]
    pairs = []
    for arm in ARMS:
        if arm!="C":
            pairs.append((arm+"/LM/K1","C/LM/K1"))
            if arm!="B":
                pairs.append((arm+"/LM/K3","C/LM/K3"))
            for key in ("answer","answer+text","options","text_last"):
                pairs.append((arm+"/post/"+key,"C/post/"+key))
        if arm!="D":
            for st in (["step1","post"] if arm=="B" else ["step1","step2","step3","post"]):
                for key in ("latent",JOINT,"concat"):
                    control = {"latent":"options",JOINT:"answer+text","concat":"text_last"}[key] if arm=="C" else key
                    pairs.append((f"D/{st}/{key}",f"{arm}/{st}/{control}"))
    result = compare(values,gold,groups,pairs)
    lines = ["# V4-0 · 冻结线性探针跨模型配对","","C 为 T1C，B 为单遍，D 为八个独立可学习位置，"
             "D2 为相同初值的冻结位置，LR5 将 D 的向量学习率乘五。B 只运行 K1。"
             "各分臂报告的逐题结果、训练题干分组和标签置乱行号均已对齐。"+NOTE,"",
             "|组别|原生各预算均错|","|---|---:|"]
    lines.extend(f"|{a}|{m['all_wrong']}|" for a,m in metadata.items())
    lines += ["","## 跨臂差值","","T1C 无隐式位置。与 C 的对照分别使用选项均值、答案加选项均值、后缀前文本末位。"
              "不同模型的差异同时包含训练目标和主干变化。","",*table(result)]
    return publish(out,dict(run_id=run,arm="ALL",protocol=protocol(),inputs=metadata,pairs=result),
                   "\n".join(lines)+"\n",{})


def build(run_id,arm,threads=8):
    check(1<=threads<=64,"Invalid CPU thread count")
    torch.set_num_threads(threads)
    out = output(run_id,arm)
    if arm=="ALL":
        return aggregate(run_id,out)
    from attention.latent_features import load_features
    summary,archives = analyze(run_id,arm,out.parent,load_features)
    return publish(out,summary,render(summary),archives)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_utilization01")
    p.add_argument("--arm",required=True,choices=(*ARMS,"ALL"))
    p.add_argument("--threads",type=int,default=8)
    print(build(**vars(p.parse_args())))
