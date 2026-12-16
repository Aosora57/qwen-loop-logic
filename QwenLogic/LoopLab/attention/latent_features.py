"""V4-0: frozen, seed-42, pre-final-norm features. No probe fitting or test inference."""
import argparse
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
sys.path[:0] = [str(HERE),str(HERE.parent),str(HERE.parent.parent)]
from attention import latent_token_train as training, latent_token_report as audit
from attention.latent_token_model import LatentModel, starts, validate_batches
from attention.short_joint import ShortJoint, dt
from rank_audit import ROOT, read, require, sha, write
import corpus
import extract

SOURCES = {"C":("t101","T1C"), "B":("latent_token01","V3B"), "D":("latent_token01","V3D"),
           "D2":("latent_token01","V3D2"), "LR5":("latent_lr5_01","V3D")}
BATCHES = {"train":(267,2492412,2499425), "dev":(36,323547,328887)}
TEXT = ["question","option_A","option_B","option_C","option_D","answer","before_suffix"]


def stages(arm):
    return ["step1","post"] if arm=="B" else ["step1","step2","step3","post"]


def slots(arm):
    return TEXT + ([] if arm=="C" else [f"R{i}" for i in range(1,9)])


def folder(run_id,arm,sources=SOURCES):
    require(arm in sources and re.fullmatch(r"[A-Za-z0-9_-]+",arm) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",run_id)
            and run_id not in {run for run,_ in sources.values()},"Invalid run or arm")
    path = ROOT/run_id/arm/"s42"
    require(path.resolve()==path,"Unsafe feature destination")
    return path


def source(arm,info):
    run,name = SOURCES[arm]
    rows,_,prior,shared = audit.old.load("u001",[42])
    ref = prior["T1C"][0]
    if arm!="C":
        _,ref = audit.load_cell(run,name,42,rows,shared,audit.cost.batches(),prior["B0"][0] if arm=="B" else ref)
    path = ROOT/run/name/"s42"
    cfg = read(path/"config.json")
    require(cfg["arm"]==name and cfg["run_id"]==run and cfg["seed"]==42 and
            cfg["budgets"]==([1] if arm=="B" else [1,2,3]),"Source identity mismatch")
    if arm=="LR5":
        require(cfg["hyperparameters"]["token_lr_multiplier"]==5,"Expected 5x LR")
    # Source inventory is validated above by the original experiment's report.
    dt._check_provenance(cfg,dict(info,source_sha256=cfg["source_sha256"]))
    return dict(run_id=run,arm=name,seed=42,chosen=ref["chosen"],sha256=ref["sha256"],
                source_sha256=cfg["source_sha256"])


def archived(ref):
    path = ROOT/ref["run_id"]/ref["arm"]/"s42"/"dev.npz"
    require(sha(path)==ref["sha256"]["dev.npz"],"Archive changed")
    with np.load(path,allow_pickle=False) as d:
        z = d["logits"]
        dt.validate_score_arrays(d["ids"],d["gold"],z,dt.index_rows("dev"),[1] if ref["arm"]=="V3B" else [1,2,3])
        return torch.from_numpy(z)


def frozen(lm,arm,path):
    if arm=="C":
        dt.reload_model(ShortJoint(lm,"T1C"),path)
        net = LatentModel(lm,"V3C",42)
    else:
        net = dt.reload_model(LatentModel(lm,SOURCES[arm][1],42),path)
    net.check_tied()
    return net.eval().requires_grad_(False)


def endpoints(bounds,offsets):
    # Keep the final byte-piece covering the final character, even when a token includes a newline.
    return [max(i for i,(lo,hi) in enumerate(offsets) if lo < end <= hi) for end in bounds[1:]]


def corrected(rows,tok,batches):
    fixed = torch.empty(len(rows),5,dtype=torch.long)
    counts = torch.zeros(5,dtype=torch.long)
    for x,pos,ix in batches:
        prompts = [extract.prompt(rows[i],tok,(0,1,2,3)) for i in ix.tolist()]
        enc = tok([s for s,_ in prompts],add_special_tokens=False,return_offsets_mapping=True,
                  padding=False,truncation=False)
        for i,tokens,old,(_,bounds),ids,offsets in zip(ix.tolist(),x.tolist(),pos.tolist(),prompts,
                enc["input_ids"],enc["offset_mapping"],strict=True):
            require(ids==tokens[:old[-1]+1],"Input changed under offset re-tokenization")
            new = endpoints(bounds,offsets)
            require(all(a<b for a,b in zip(new,new[1:])) and new[-1]==old[-1]-9,"Endpoint alignment")
            fixed[i] = torch.tensor(new)
            counts += fixed[i]!=torch.tensor(old[1:6])
    return fixed,dict(zip(TEXT[:5],counts.tolist()))


def columns(pos,n,ends):
    start = starts(pos)[:,None]
    return torch.cat((ends,pos[:,-1:]+n,start-1,start+torch.arange(n,device=pos.device)),dim=1)


def groups(rows,split):
    if split=="dev":
        return torch.tensor([r["stem_group"] for r in dt.check_dev(rows)])
    lookup = {}
    return torch.tensor([lookup.setdefault(corpus.key(r),len(lookup)) for r in rows])


def readout(net,h):
    z = net.base.model.norm(h)
    with torch.autocast(device_type=h.device.type,enabled=False):
        return z.float() @ net.base.lm_head.weight[32:36].float().T


@torch.no_grad()
def collect(net,arm,ds,rows,split,ends,expected=None):
    batches,y,_ = ds
    names = stages(arm)
    k = len(names)-1
    require(not net.training and not any(p.requires_grad for p in net.parameters()),"Expected frozen model")
    require((split=="dev")== (expected is not None) and len(rows)==len(y),"Missing reference or labels")
    device = y.device
    width = net.base.lm_head.weight.shape[1]
    data = dict(ids=[str(r["example_id"]) for r in rows],gold=y.cpu(),stem_group=groups(rows,split),
                stages=names,slots=slots(arm),logits=torch.empty(len(y),4),last_logits=torch.empty(len(y),4))
    for name in names:
        data[name] = torch.empty(len(y),len(data["slots"]),width,dtype=torch.bfloat16)
    ends = ends.to(device)
    with dt.autocast_ctx(device):
        for x,pos,ix in batches:
            col = columns(pos,net.n_tokens,ends[ix])
            row = torch.arange(len(x),device=device)[:,None]
            selected = {}

            def observe(event,step,h):
                if event in ("step","suffix"):
                    key = f"step{step}" if event=="step" else "post"
                    selected[key] = h[row,col]

            z = net(x,pos,k,observer=observe)
            require(list(selected)==names,"Incomplete observation")
            post = selected["post"]
            require(torch.equal(readout(net,post[:,5].contiguous()),z),"Decision row mismatch")
            last = readout(net,post[:,-1].contiguous())
            idx = ix.cpu()
            data["logits"][idx] = z.cpu()
            data["last_logits"][idx] = last.cpu()
            for name,h in selected.items():
                require(h.dtype==torch.bfloat16,"Expected original BF16 states")
                data[name][idx] = h.cpu()
    scores = [] if expected is None else [dt.predict(net,ds,j)[0].cpu() for j in range(1,k)]
    data["all_logits"] = torch.stack(scores+[data["logits"]],dim=1)
    validate(data,arm,rows,split,width,expected)
    return data


def validate(data,arm,rows,split,width,expected):
    n = len(rows)
    names = stages(arm)
    require(data["ids"]==[str(r["example_id"]) for r in rows] and
            torch.equal(data["gold"],torch.tensor([r["answer"] for r in rows])) and
            torch.equal(data["stem_group"],groups(rows,split)),"Rows or labels changed")
    require(data["slots"]==slots(arm) and data["stages"]==names,"Feature layout changed")
    for key in names:
        h = data[key]
        require(h.dtype==torch.bfloat16 and h.shape==(n,len(slots(arm)),width) and
                all(torch.isfinite(b).all() for b in h.split(512)),"Invalid features")
    for key in ("logits","last_logits","all_logits"):
        z = data[key]
        shape = (n,4) if key!="all_logits" else (n,1 if split=="train" else len(names)-1,4)
        require(z.dtype==torch.float32 and z.shape==shape and torch.isfinite(z).all(),"Invalid scores")
    require(torch.equal(data["logits"],data["all_logits"][:,-1]),"Main score mismatch")
    if split=="dev":
        require(torch.equal(data["all_logits"],expected),"Original dev logits differ")


def load_features(run_id,arm,split,*,sources=None,extractor_sha256=None):
    """Return CPU tensors in source row order. Pool or concatenate the final eight slots downstream."""
    require(split in BATCHES,"Invalid split")
    sources = SOURCES if sources is None else sources
    path = folder(run_id,arm,sources)
    meta = read(path/"summary.json")
    ref = meta["source"]
    require(meta["arm"]==arm and meta["run_id"]==run_id and meta["seed"]==ref["seed"]==42 and
            (ref["run_id"],ref["arm"])==sources[arm] and meta["exact_dev"] and
            meta["script_sha256"]==(extractor_sha256 or sha(Path(__file__))),"Invalid feature provenance")
    origin = ROOT/ref["run_id"]/ref["arm"]/"s42"
    for f in ("config.json","best.pt","dev.npz"):
        require(sha(origin/f)==ref["sha256"][f],"Source changed")
    file = path/f"{split}.pt"
    require(file.resolve()==file and sha(file)==meta["files"][file.name],"Feature digest mismatch")
    data = torch.load(file,map_location="cpu",weights_only=True,mmap=True)
    rows = dt.tr.load_chinese_splits()[int(split=="dev")]
    validate(data,arm,rows,split,1024,archived(ref) if split=="dev" else None)
    return data


def run(run_id,arm):
    out = folder(run_id,arm)
    require(not out.exists(),"Existing feature directory")
    card = training.card()
    require(audit.old.joint.CARDS.get(card["uuid"])==card["physical_index"],"Unexpected hardware")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    device = dt.select_device()
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one GPU")
    info = training.provenance(device,training.ARMS["V3D"])
    require(info["environment"]["visible_devices_env"]==card["uuid"],"GPU mismatch")
    ref = source(arm,info)
    path = ROOT/ref["run_id"]/ref["arm"]/"s42"/"best.pt"
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = frozen(lm,arm,path)
    require(lm.lm_head.weight.shape[1]==1024 and all(p.dtype==torch.bfloat16 for p in lm.parameters()),
            "Expected native Qwen3 BF16 backbone")
    train,dev,_ = dt.tr.load_chinese_splits()
    files,stats = {},{}
    for split,rows in (("dev",dev),("train",train)):
        ds = dt.make_batches(rows,tok,device)
        validate_batches(ds)
        actual = len(ds[0]),ds[2],sum(x.numel() for x,_,_ in ds[0])
        require(actual==BATCHES[split],"Batch drift")
        expected = archived(ref) if split=="dev" else None
        ends,fixes = corrected(rows,tok,ds[0])
        dt.sync(device,reset=True)
        start = time.perf_counter()
        data = collect(net,arm,ds,rows,split,ends,expected)
        stats[split] = dict(n=len(rows),endpoint_fixes=fixes,batches=actual[0],tokens=actual[1],padded=actual[2],
            seconds=time.perf_counter()-start,peak_gib=dt.peak(device),
            correct=int((data["logits"].argmax(1)==data["gold"]).sum()),
            last_correct=int((data["last_logits"].argmax(1)==data["gold"]).sum()))
        if split=="dev":
            out.mkdir(parents=True,exist_ok=False)
        file = out/f"{split}.pt"
        with file.open("xb") as f:
            torch.save(data,f)
        files[file.name] = sha(file)
        print(arm,split,stats[split],flush=True)
        del ds,data
    require(sha(path)==ref["sha256"]["best.pt"],"Checkpoint changed during extraction")
    write(out/"summary.json",dict(run_id=run_id,arm=arm,seed=42,source=ref,files=files,stats=stats,
          stages=stages(arm),slots=slots(arm),exact_dev=True,card=card,environment=info["environment"],
          precision=info["precision"],script_sha256=sha(Path(__file__)),index_sha256=sha(dt.tr.EVAL_INDEX),
          features="bfloat16 before final norm",last_slot=slots(arm)[-1],width=1024))
    print(out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="latent_utilization01")
    parser.add_argument("--arm",choices=SOURCES,required=True)
    run(**vars(parser.parse_args()))
