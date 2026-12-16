"""V3 full fine-tuning and independent dev replay. Launch via run_on_card.py 3 or 4."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import compute_train as compute
from attention.latent_token_model import LatentModel, ARMS, validate_batches
from attention.short_joint import dt, require, save_json, transfer
from attention.preservation_timing import card

TRAIN_ARMS = ("V3B","V3D","V3D1","V3D2","V3D4","V3E4","V3E16")
sha = dt.tr.sha256_file


def provenance(device, spec):
    info = transfer.provenance(device, spec)
    for name in ("short_joint.py", "preservation_timing.py", "compute_train.py",
                 "latent_token_model.py", "latent_token_train.py"):
        path = HERE/name
        info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = sha(path)
    return info


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def norms(x):
    return x.detach().norm(dim=-1).tolist()


def changed(x, y):
    return (x.bfloat16()!=y.bfloat16()).float().mean(-1).tolist()


@torch.no_grad()
def initialization(net):
    z = net.initial_tokens.cpu()
    require(z.dtype == net.reasoning_tokens.dtype == torch.float32 and torch.isfinite(z).all()
            and z.shape == (net.spec["token_rows"],net.base.config.hidden_size)
            and torch.equal(net.initial_tokens,net.reasoning_tokens)
            and net.initial_tokens.data_ptr()!=net.reasoning_tokens.data_ptr()
            and net.reasoning_tokens.requires_grad == net.spec["token_trainable"],
            "Unexpected token initialization")
    return dict(sha256=tensor_sha(z),dtype="float32",mean=z.mean().item(),std=z.std(correction=0).item(),
                rms=z.square().mean().sqrt().item(),row_norm=norms(z))


@torch.no_grad()
def token_stats(net):
    z,initial = net.reasoning_tokens.cpu(),net.initial_tokens.cpu()
    require(torch.isfinite(z).all() and (net.spec["token_trainable"] or torch.equal(z,initial)),
            "Invalid or mutated frozen token")
    delta = z-initial
    return dict(sha256=tensor_sha(z),row_norm=norms(z),delta_norm=norms(delta),
                relative_delta=(delta.norm(dim=1)/initial.norm(dim=1).clamp_min(1e-30)).tolist(),
                bf16_changed=changed(z,initial),bf16_delta_norm=norms(z.bfloat16().float()-initial.bfloat16().float()))


def configuration(args, net, info, nt):
    spec = net.spec
    net.check_tied()
    base = sum(p.numel() for p in net.base.parameters())
    total = sum(p.numel() for p in net.parameters())
    names = dt.tr._new_param_names(net)
    learn = spec["token_trainable"]
    require(names == (["reasoning_tokens"] if learn else []) and
            total-base == (net.reasoning_tokens.numel() if learn else 0), "Unexpected extra parameters")
    hp = dict(dt.tr.HYPER, micro_scale=args.micro_scale, optimizer_fused=info["environment"]["device"]=="cuda",
              microbatch_token_budget=dt.tr.MICRO_TOKEN_BUDGET if spec["single"] else compute.LIMIT,
              budget_sampling="uniform 1..4 for partition, execute K=1" if spec["single"] else
                              "independent K1,K3; mean loss",
              schedule_steps=2 if args.smoke else 801,selection_steps=[] if args.smoke else [267,534,801])
    return dict(run_id=args.run_id,arm=args.arm,seed=args.seed,smoke=args.smoke,short=False,
                deterministic=args.deterministic,gate_path="P0",mode="causal",arm_spec=spec,**spec,
                params=total,base_params=base,new_params=total-base,tied_embeddings=True,new_param_names=names,
                trainable_tensors=len(list(net.parameters())),projection_width=None,hyperparameters=hp,
                initialization=initialization(net),
                data=dict(train=12126,dev=1562,test=1594,train_tokens=nt,manifest=info["data_manifest"]),
                **{k:v for k,v in info.items() if k!="data_manifest"})


def geometry(batch, n_tokens, partition_k, scale):
    """Cut original-width rows, then count all inserted positions in each forward."""
    x,pos,ix = batch
    width = x.shape[1]+n_tokens
    size = (dt.tr._micro_size(x,partition_k,scale) if partition_k else
            max(1,int(compute.LIMIT*scale)//x.shape[1]))
    lengths = (pos[:,-1]+1+n_tokens).tolist()
    require(len(lengths)==len(ix) and min(lengths)>n_tokens and max(lengths)<=width,"Bad endpoints")
    micro = []
    for start in range(0,len(ix),size):
        part = lengths[start:start+size]
        micro.append(dict(n=len(part),valid_tokens=sum(part),padded_tokens=len(part)*width))
    return dict(n=len(ix),width=width,original_width=x.shape[1],partition_k=partition_k,
                valid_tokens=sum(lengths),padded_tokens=width*len(ix),padding_tokens=width*len(ix)-sum(lengths),
                microbatches=micro)


def training_state(net, device):
    params,master,opt = dt.training_state(net,device)
    optimized = opt.param_groups[0]["params"]
    require(len(optimized)==len(master)==len(set(map(id,master))) and all(
            q is m and m.dtype==torch.float32 and m.data_ptr()!=p.data_ptr()
            for p,m,q in zip(params,master,optimized,strict=True)), "Invalid FP32 master mapping")
    index = next((i for i,p in enumerate(params) if p is net.reasoning_tokens),None)
    require((index is not None)==net.spec["token_trainable"],"Token missing from optimizer")
    if index is not None:
        require(torch.equal(master[index],net.reasoning_tokens),"Master initialization")
    return params,master,opt,index


@torch.no_grad()
def copy_back(params,master):
    # Mixed destinations include FP32 token rows and BF16 Qwen parameters.
    for p,m in zip(params,master,strict=True):
        p.copy_(m)


def update(net, ds, batch, budgets, shape, state, scheduler):
    params,master,opt,index = state
    x,pos,ix = ds[0][batch]
    opt.zero_grad(set_to_none=True)
    net.zero_grad(set_to_none=True)
    total,start = 0.,0
    lr = opt.param_groups[0]["lr"]
    for part in shape["microbatches"]:
        sel = slice(start,start+part["n"])
        start = sel.stop
        with dt.autocast_ctx(x.device):
            y = ds[1][ix[sel]]
            losses = [transfer.loss(net(x[sel],pos[sel],k),y) for k in budgets]
            value = (losses[0] if len(losses)==1 else .5*(losses[0]+losses[1])).sum()/len(ix)
        total += float(value.detach())
        require(math.isfinite(total),"Nonfinite batch loss")
        value.backward()
    require(start==len(ix),"Incomplete microbatch schedule")
    with torch.no_grad():
        previous = net.reasoning_tokens.detach().clone()
        for p,m in zip(params,master,strict=True):
            require(p.grad is not None,"Disconnected trainable parameter")
            m.grad = p.grad.float()
            p.grad = None
        raw = [] if index is None else norms(master[index].grad)
        norm = torch.nn.utils.clip_grad_norm_(master,dt.tr.HYPER["grad_clip"],error_if_nonfinite=True)
        clipped = [] if index is None else norms(master[index].grad)
        opt.step()
        scheduler.step()
        copy_back(params,master)
        opt.zero_grad(set_to_none=True)
        z = net.reasoning_tokens
        require(torch.equal(z,net.initial_tokens if index is None else master[index]),"FP32 token copy mismatch")
        return dict(loss=total,grad_norm=float(norm),lr=lr,token_grad=raw,token_grad_clipped=clipped,
                    token_update=norms(z-previous),token_bf16_changed=changed(z,previous))


def train(net, ds, valid, cfg, out):
    bs,y,nt = ds
    hp,smoke,selection = cfg["hyperparameters"],cfg["smoke"],cfg["selection_budget"]
    seed = cfg["seed"]
    data_rng,budget_rng = random.Random(seed),random.Random(2026+seed)
    state = training_state(net,y.device)
    scheduler = dt.tr._scheduler(state[2],hp["schedule_steps"])
    ks = cfg["joint_budgets"] or [1]
    steps, history, candidates = [],[],[]
    chosen,best = None,(-1,-math.inf)
    shapes = {(b,k):geometry(item,net.n_tokens,k,hp["micro_scale"]) for b,item in enumerate(bs)
              for k in (range(1,5) if cfg["single"] else [0])}
    for epoch in range(1,2 if smoke else hp["epochs"]+1):
        order = dt.tr._epoch_batches(len(bs),data_rng,budget_rng)
        offset = len(steps)
        net.train()
        dt.sync(y.device,reset=True)
        start = time.perf_counter()
        for b,k in (order[:2] if smoke else order):
            shape = shapes[b,k if cfg["single"] else 0]
            entry = update(net,ds,b,ks,shape,state,scheduler)
            steps.append(dict(step=len(steps)+1,data_pass=epoch,batch=b,budgets=ks,
                              **entry,**shape,**compute.costs(shape,ks)))
            if smoke or len(steps) in (1,2,10) or len(steps)%80==0:
                print(cfg["arm"],len(steps),"loss",entry["loss"],"grad",entry["grad_norm"],"lr",entry["lr"],flush=True)
        dt.sync(y.device)
        row = dict(epoch=epoch,start_step=offset+1,end_step=len(steps),seconds=round(time.perf_counter()-start,4),
                   peak=dt.peak(y.device),tokens=token_stats(net),**compute.totals(steps[offset:]))
        if smoke:
            dt.tr.save_state(net,out/"best.pt")
        else:
            z = dt.predict(net,valid,selection)[0]
            candidates.append(z.cpu().numpy())
            d = dt.score(z,valid[1])
            rank = d["correct"],-d["nll"]
            row.update(dev=d,selected=rank>best)
            if rank>best:
                chosen,best = epoch,rank
                dt.tr.save_state(net,out/"best.pt")
        history.append(row)
        print("epoch",epoch,row.get("dev"),"layer_tokens",row["layer_tokens"],flush=True)
    require(len(steps)==scheduler.last_epoch==hp["schedule_steps"],"Incomplete schedule")
    grads,delta = {},{}
    if cfg["token_trainable"]:
        grad = np.array([s["token_grad_clipped"] for s in steps])
        require((grad.max(0)>0).all() and min(history[-1]["tokens"]["delta_norm"])>0,
                "Missing token gradient or update")
        grads["reasoning_tokens"] = float(grad.max())
        delta["reasoning_tokens"] = max(history[-1]["tokens"]["delta_norm"])
    meta = {k:cfg[k] for k in ("run_id","arm","seed","smoke","short","gate_path","params","new_params",
                               "base_params","head","deterministic","initialization")}
    meta.update(updates=len(steps),train_tokens=nt,selection_k=selection,chosen=chosen,history=history,
                chosen_step=history[chosen-1]["end_step"] if chosen else None,steps=steps,micro_scale=hp["micro_scale"],
                total_seconds=round(sum(r["seconds"] for r in history),4),peak_gib=max(r["peak"] for r in history),
                device=str(y.device),new_param_grads=grads,new_param_delta=delta,
                master=dict(dtype="float32",tensor_count=len(state[1]),token_index=state[3],copy="per_tensor",verified=True),
                **compute.totals(steps))
    if not smoke:
        rows = dt.index_rows("dev")
        ids = np.array([r["example_id"] for r in rows])
        gold = valid[1].cpu().numpy()
        z = np.stack(candidates,axis=1)
        require([h["end_step"] for h in history]==hp["selection_steps"] and z.shape==(len(rows),3,4)
                and np.isfinite(z).all() and np.array_equal(gold,[r["answer"] for r in rows]),"Invalid candidates")
        with (out/"candidates.npz").open("xb") as fp:
            np.savez_compressed(fp,ids=ids,gold=gold,logits=z,budget=selection,steps=hp["selection_steps"])
        meta.update(candidates_sha256=sha(out/"candidates.npz"))
    return meta


@torch.no_grad()
def initial_effect(net, valid, k, normal):
    """Compare the same trained backbone with its saved token initialization, never refit."""
    z = dt.predict(net,valid,k)[0]
    require(torch.equal(z.cpu(),normal.cpu()),"Repeat logits changed")
    net.eval()
    reset = torch.empty_like(z)
    with dt.autocast_ctx(z.device):
        for x,pos,ix in valid[0]:
            reset[ix] = net(x,pos,k,tokens=net.initial_tokens).float()
    require(torch.isfinite(reset).all(),"Nonfinite initial intervention")
    if not net.spec["token_trainable"]:
        require(torch.equal(reset,z),"Frozen intervention changed logits")
    delta = (reset-z).abs()
    effect = dict(k=k,n=len(z),max_abs_diff=delta.max().item(),mean_abs_diff=delta.mean().item(),
                  changed_logits=int((delta>0).sum()),changed_answers=int((z.argmax(1)!=reset.argmax(1)).sum()),
                  normal=dt.score(z,valid[1]),initial=dt.score(reset,valid[1]),repeat_max_abs_diff=0.)
    return effect,reset.cpu().numpy()


@torch.no_grad()
def smoke_reload(net,valid,meta,out,factory):
    ks = net.spec["budgets"]
    before = [dt.predict(net,valid,k)[0] for k in ks]
    loaded = dt.reload_model(factory(),out/"best.pt")
    require(tensor_sha(loaded.initial_tokens)==meta["initialization"]["sha256"] and
            token_stats(loaded)==meta["history"][-1]["tokens"],"Saved token state mismatch")
    for k,z in zip(ks,before,strict=True):
        require(torch.equal(z,dt.predict(loaded,valid,k)[0]),"Reload logits changed")
    effect,_ = initial_effect(loaded,valid,ks[-1],before[-1])
    # Compare final decision hidden states on the same padded prompt batch.
    x,pos,_ = valid[0][0]
    states = []
    def observe(event,step,h):
        if event=="suffix":
            states.append(h[torch.arange(len(x),device=x.device),pos[:,-1]+loaded.n_tokens].float())
    with dt.autocast_ctx(x.device):
        loaded(x,pos,ks[-1],observer=observe)
        loaded(x,pos,ks[-1],tokens=loaded.initial_tokens,observer=observe)
    effect["hidden_max_abs_diff"] = float((states[0]-states[1]).abs().max())
    if net.spec["token_trainable"]:
        require(effect["max_abs_diff"]>0 and effect["hidden_max_abs_diff"]>0 and
                max(meta["history"][-1]["tokens"]["bf16_changed"])>0, "No effective token update")
    meta.update(eval_budgets=ks,reload_max_diff=0.,state_dict_keys_match=True,initial_effect=effect)


def evaluate(args,out,info,net,dev,valid):
    from tempfile import TemporaryDirectory
    files = ("dev.npz","initial.npz","eval_dev.json")
    require(not any((out/name).exists() for name in files),"Evaluation already exists")
    cfg,t = [json.loads((out/name).read_text("utf8")) for name in ("config.json","train.json")]
    want = configuration(args,net,info,cfg["data"]["train_tokens"])
    require(all(cfg.get(k)==v for k,v in want.items() if k!="environment"),"Config drift")
    hp = cfg["hyperparameters"]
    best = max(range(3),key=lambda i:(t["history"][i]["dev"]["correct"],-t["history"][i]["dev"]["nll"]))
    require(len(t["history"])==3 and t["updates"]==hp["schedule_steps"] and t["chosen"]==best+1
            and t["selection_k"]==cfg["selection_budget"] and t["chosen_step"]==hp["selection_steps"][best]
            and t["initialization"]==cfg["initialization"] and sha(out/"candidates.npz")==t["candidates_sha256"],
            "Training, selection or candidate digest mismatch")
    # dt.evaluate emits an interim JSON. Publish only after the additional checks.
    with TemporaryDirectory(dir=out) as tmp:
        draft = Path(tmp)
        for name in ("config.json","train.json","best.pt"):
            (draft/name).symlink_to((out/name).resolve())
        meta = dt.evaluate(args,draft,info,net,dev,valid)
        require(token_stats(net)==t["history"][best]["tokens"] and
                tensor_sha(net.initial_tokens)==cfg["initialization"]["sha256"],"Token reload drift")
        k = t["selection_k"]
        with np.load(draft/"dev.npz",allow_pickle=False) as data,np.load(out/"candidates.npz",allow_pickle=False) as c:
            ids,gold,z = data["ids"],data["gold"],data["logits"]
            require(np.array_equal(ids,c["ids"]) and np.array_equal(gold,c["gold"])
                    and np.array_equal(c["steps"],hp["selection_steps"]) and int(c["budget"])==k
                    and np.array_equal(z[:,-1],c["logits"][:,best]),"Selected logits drift")
        effect,reset = initial_effect(net,valid,k,torch.from_numpy(z[:,-1]))
        require(effect["normal"]==t["history"][best]["dev"],"Selected score mismatch")
        with (draft/"initial.npz").open("xb") as fp:
            np.savez_compressed(fp,ids=ids,gold=gold,logits=reset,budget=k)
        padded = sum(x.numel() for x,_,_ in valid[0])+len(ids)*net.n_tokens
        meta.update(exact_selected=True,train_sha256=sha(out/"train.json"),dev_sha256=sha(draft/"dev.npz"),
                    initial_sha256=sha(draft/"initial.npz"),candidates_sha256=t["candidates_sha256"],
                    initialization=cfg["initialization"],tokens=token_stats(net),initial_effect=effect,
                    padded_tokens=padded,valid_tokens=valid[2]+len(ids)*net.n_tokens,
                    layer_tokens={str(i):padded*(28+4*(i-1)) for i in cfg["budgets"]})
        save_json(draft/"eval_dev.json",meta)
        for name in files:
            os.link(draft/name,out/name)
    return meta


def run(args):
    require(args.deterministic and 0<=args.seed<2**32 and 0<args.micro_scale<=1 and args.arm in TRAIN_ARMS,
            "Invalid experiment arguments")
    out = dt.tr.run_dir(args.run_id,args.arm,args.seed)
    require(out.resolve()==out and args.run_id!="reference","Unsafe destination")
    if args.eval:
        require((out/"train.json").is_file() and not (out/"dev.npz").exists(),"Incomplete or scored run")
    else:
        require(not out.exists(),"Run already exists")
    device_info = card()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device()
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one GPU")
    info = provenance(device,ARMS[args.arm])
    info["environment"]["physical_card"] = device_info
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    net = LatentModel(lm,args.arm,args.seed).to(device)
    require(sum(p.numel() for p in lm.parameters())==596049920 and
            all(p.dtype==torch.bfloat16 and p.requires_grad for p in lm.parameters()),"Unexpected backbone")
    rows,dev,_ = dt.tr.load_chinese_splits()
    dt.check_dev(dev)
    valid = dt.make_batches(dev[:32] if args.smoke else dev,tok,device)
    validate_batches(valid)
    if args.eval:
        return evaluate(args,out,info,net,dev,valid)
    ds = dt.make_batches(rows,tok,device)
    validate_batches(ds)
    require(len(ds[0])==267 and ds[2]==2492412 and sum(x.numel() for x,_,_ in ds[0])==2499425,
            "Unexpected training batches")
    cfg = configuration(args,net,info,ds[2])
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"config.json",cfg)
    meta = train(net,ds,valid,cfg,out)
    if args.smoke:
        gc.collect()
        torch.cuda.empty_cache()
        def fresh():
            _,base = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
            return LatentModel(base,args.arm,args.seed).to(device)
        smoke_reload(net,valid,meta,out,fresh)
        print("smoke",meta["initial_effect"],flush=True)
    meta.update(checkpoint_sha256=sha(out/"best.pt"),config_sha256=sha(out/"config.json"))
    save_json(out/"train.json",meta)
    print("done",args.arm,meta["updates"],meta["chosen_step"],flush=True)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--arm",required=True,choices=TRAIN_ARMS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--micro-scale",type=float,default=1.)
    p.add_argument("--deterministic",required=True,action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--eval",action="store_true")
    run(p.parse_args())
