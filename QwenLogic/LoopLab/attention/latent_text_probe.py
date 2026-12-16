"""V4 matched last-eight-text readout. GPU extraction per arm, separate CPU fitting and report."""
import argparse
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__=="__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",TOKENIZERS_PARALLELISM="false")
    if "--report" in sys.argv:
        os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import latent_features as features, latent_util_dispatch as dispatch
from attention import latent_util_report as audit, latent_util_mechanism as mechanism
from attention import latent_probe as probe
from verify_decision import ROOT,INDEX,check,digest,read,match

dt,train = features.dt,dispatch.train
SOURCE = "latent_util_train01"
TEXT = {"C":"T1C","V41T":"V41T"}
LATENT = {"D":("latent_utilization01","V3D"),"V41A":("latent_mechanism01","V41A")}
STAGES = ("step3","post")
KEYS = ("mean","answer","answer+mean","answer+answer")


def destination(run,arm):
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*",run) and run not in
          (SOURCE,"reference","latent_mechanism01","latent_utilization01","t101","latent_token01"),"Bad run")
    out = ROOT/run/arm/"s42" if arm else ROOT/run/"reports/dev42"
    check(not out.exists() and out.resolve()==out,"Unsafe or existing destination")
    return out


@torch.no_grad()
def capture(net,ds):
    batches,y,_ = ds
    check(not net.n_tokens and not net.training and not any(p.requires_grad for p in net.parameters()),
          "Expected frozen text control")
    z = torch.empty(len(y),4)
    result = {k:torch.empty(len(y),2,net.hidden_size) for k in STAGES}
    with dt.autocast_ctx(y.device):
        for x,pos,ix in batches:
            ends = features.starts(pos)
            check((ends>=8).all(),"Insufficient text")
            cols = ends[:,None]+torch.arange(-8,0,device=x.device)
            row = torch.arange(len(x),device=x.device)
            seen = {}
            def observe(event,step,h):
                if step==3 and event in ("step","suffix"):
                    # Same original positions as V41T. Match CPU FP32 pooling used by latent_probe.
                    text = h[row[:,None],cols].cpu().float().mean(1)
                    answer = h[row,pos[:,-1]].cpu().float()
                    seen["step3" if event=="step" else "post"] = torch.stack((answer,text),1)
            idx = ix.cpu()
            z[idx] = net(x,pos,3,observer=observe).cpu()
            check(tuple(seen)==STAGES,"Missing stage")
            for key in STAGES:
                result[key][idx] = seen[key]
    check(all(torch.isfinite(item).all() for item in (*result.values(),z)),"Nonfinite output")
    return dict(result,logits=z)


def ref(record):
    return dict(run_id=record["run_id"],arm=record["arm"],seed=42,chosen=record["chosen"],sha256=record["sha256"])


def extract(run,arm):
    out = destination(run,arm)
    gpu = dispatch.card()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    device = dt.select_device()
    check(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one GPU")
    _,values,records = audit.load(SOURCE,[] if arm=="C" else [arm])
    name = TEXT[arm]
    src = ref(records[name])
    path = ROOT/src["run_id"]/name/"s42"
    cfg = read(path/"config.json")
    info = train.provenance(device,train.ARMS["V41T"])
    audit.verify_card(dict(info["environment"],physical_card=gpu))
    if arm=="C":
        info["source_sha256"] = cfg["source_sha256"]  # Historical hashes checked by audit.load.
    dt._check_provenance(cfg,info)
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    if arm=="C":
        net = features.frozen(lm,"C",path/"best.pt")
    else:
        net = dt.reload_model(train.UtilModel(lm,arm,42).to(device),path/"best.pt").requires_grad_(False)
        check(train.hashes(net)==records[name]["classifier_sha256"],"Classifier mismatch")
    training,dev,_ = dt.tr.load_chinese_splits()
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp)/"data"
        draft.mkdir()
        files = {}
        for split,rows in (("dev",dev),("train",training)):
            ds = dt.make_batches(rows,tok,device)
            features.validate_batches(ds)
            check((len(ds[0]),ds[2],sum(x.numel() for x,_,_ in ds[0]))==features.BATCHES[split],"Batch drift")
            data = capture(net,ds)
            data.update(ids=[str(r["example_id"]) for r in rows],gold=ds[1].cpu(),stem_group=features.groups(rows,split))
            if split=="dev":
                check(np.array_equal(data["logits"].numpy(),values[name+"@3"]),"Original K3 mismatch")
            f = draft/f"{split}.pt"
            torch.save(data,f)
            files[f.name] = digest(f)
            print(arm,split,len(rows),flush=True)
            del ds,data
        check(digest(path/"best.pt")==src["sha256"]["best.pt"],"Changed checkpoint")
        probe.rank.write(draft/"summary.json",dict(run_id=run,arm=arm,source=src,files=files,card=gpu,
            environment=info["environment"],exact_k3=True,index_sha256=digest(INDEX),script_sha256=digest(Path(__file__))))
        check(not out.exists(),"Existing destination")
        draft.rename(out)
    print(out)


def designs(data):
    for stage in STAGES:
        answer,mean = data[stage].unbind(1)
        for key,x in zip(KEYS,(mean,answer,torch.cat((answer,mean),1),torch.cat((answer,answer),1)),strict=True):
            yield stage+"/"+key,x


def fit(data):
    val,perm = probe.partition(data["stem_group"].numpy())
    y = torch.eye(4,dtype=torch.float64)[data["gold"]]
    targets = torch.cat((y,y[perm]),1)
    models,selection = {},{}
    for name,x in designs(data):
        for prefix,(model,record) in zip(("","shuffle/"),probe.fit(x,targets,torch.from_numpy(val)),strict=True):
            models[prefix+name],selection[prefix+name] = model,record
    return models,selection


def score(data,models):
    values = {}
    for name,x in designs(data):
        for prefix in ("","shuffle/"):
            w,b = models[prefix+name]
            values[prefix+name] = (x.double()@w+b).numpy()
    return values


def text_scores(run,arm,record,axes,native):
    path = ROOT/run/arm/"s42"
    s = read(path/"summary.json")
    match(s,arm=arm,run_id=run,source=ref(record),script_sha256=digest(Path(__file__)),
          exact_k3=True,index_sha256=digest(INDEX))
    check(s["card"]["physical_index"] in (4,5,6,7),"Unexpected extraction GPU")
    audit.verify_card(dict(s["environment"],physical_card=s["card"]))
    def load(split):
        f = path/f"{split}.pt"
        check(f.resolve()==f and digest(f)==s["files"][f.name],"Feature digest mismatch")
        data = torch.load(f,map_location="cpu",mmap=True,weights_only=True)
        for key,v in probe.axis(data).items():
            check(np.array_equal(v,axes[split,key]),"Row or fold drift")
        for stage in STAGES:
            h = data[stage]
            check(h.shape==(len(data["ids"]),2,1024) and h.dtype==torch.float32 and torch.isfinite(h).all(),
                  "Invalid states")
        return data
    models,selection = fit(load("train"))
    dev = load("dev")
    check(np.array_equal(native,dev["logits"].numpy()),"K3 archive changed")
    return score(dev,models),dict(summary_sha256=digest(path/"summary.json"),selection=selection,**s)


def contrasts(values,gold,groups):
    pairs,formulas = [],{}
    for stage in STAGES:
        for key in KEYS:
            a,b,c,d = (f"{arm}/{stage}/{key}" for arm in ("V41A","D","V41T","C"))
            pairs.extend(((a,b),(c,d)))
            formulas[stage+"/"+key] = (a,b,c,d)
        for arm in (*TEXT,*LATENT):
            prefix = arm+"/"+stage+"/"
            pairs.extend((prefix+"answer+mean",prefix+k) for k in ("answer","answer+answer"))
    hits = {name:z.argmax(1)==gold for name,z in values.items()}
    return dict(metrics=probe.statistics(values,gold),pairs=probe.compare(values,gold,groups,pairs),
                did=mechanism.difference(hits,groups,formulas))


def render(s):
    lines = ["# 末八行文本与隐式行的匹配探针","",
             "固定 seed 42、K3。step3 为第三次阻尼更新出口，post 为全部后置层输出，均取最终归一化前状态。"
             "C 和 V41T 的 mean 是后缀前八个普通文本位置的均值，D 和 V41A 使用八个隐式位置。"
             "单项宽度 1,024，联合宽度 2,048。训练集按题干内部分割选岭系数，开发集只评估。","",
             "差中差 = (V41A − D) − (V41T − C)。正值表示隐式组的准确率变化更大。"
             "按相同题干抽样 10,000 次给出配对区间。事后单种子比较，无法据此推断主模型真实利用程度。","",
             "|阶段与探针|D 正确|V41A 正确|C 正确|V41T 正确|隐式 Δ pp|文本 Δ pp|差中差 pp|95% 区间|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key,r in s["did"].items():
        stats = [s["metrics"][a+"/"+key] for a in ("D","V41A","C","V41T")]
        b,a,d,c = [m["top1"]*100 for m in stats]
        lines.append("|"+key+"|"+"|".join(str(m["correct"]) for m in stats)+
                     f"|{a-b:+.4f}|{c-d:+.4f}|{r['delta_pp']:+.4f}|{r['ci95']}|")
    return "\n".join(lines+["","## 配对分解","",*probe.table(s["pairs"])])+"\n"


def report(run,threads):
    out = destination(run,None)
    torch.set_num_threads(threads)
    _,native,records = audit.load(SOURCE,["V41A","V41T"])
    axes,values,sources = {},{},{}
    for arm,(old,name) in LATENT.items():
        archived,sources[arm] = mechanism.read_probe(ROOT/old/arm/"s42",old,arm,ref(records[name]),axes)
        check(np.array_equal(archived["LM/K3"],native[name+"@3"]),"Native score mismatch")
        for stage in STAGES:
            for key in KEYS:
                for prefix in ("","shuffle/"):
                    k = prefix+stage+"/"+key
                    values[arm+"/"+k] = archived[k.replace("mean","latent")]
    for arm,name in TEXT.items():
        scores,sources[arm] = text_scores(run,arm,records[name],axes,native[name+"@3"])
        if arm=="C":
            old = "latent_utilization01"
            original,sources["C_reference"] = mechanism.read_probe(ROOT/old/arm/"s42",old,arm,ref(records[name]),axes)
            for k,z in scores.items():
                if "mean" not in k:
                    check(np.allclose(original[k],z,rtol=1e-9,atol=1e-10) and
                          np.array_equal(original[k].argmax(1),z.argmax(1)),"Old C probe changed")
        values.update({arm+"/"+k:v for k,v in scores.items()})
    y,groups = axes["dev","gold"],axes["dev","stem_group"]
    summary = dict(run_id=run,seed=42,n=len(y),sources=sources,protocol=probe.protocol(),
                   script_sha256=digest(Path(__file__)),**contrasts(values,y,groups))
    dev = {key:v for (split,key),v in axes.items() if split=="dev"}
    train_rows = {key:v for (split,key),v in axes.items() if split=="train"}
    dev.update(names=np.asarray(list(values)),scores=np.stack(list(values.values()),1))
    print(probe.publish(out,summary,render(summary),{"predictions.npz":dev,"partition.npz":train_rows}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="latent_text_probe01")
    p.add_argument("--threads",type=int,choices=range(1,65),default=8)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm",choices=TEXT)
    mode.add_argument("--report",action="store_true")
    args = p.parse_args()
    if args.report:
        report(args.run_id,args.threads)
    else:
        extract(args.run_id,args.arm)
