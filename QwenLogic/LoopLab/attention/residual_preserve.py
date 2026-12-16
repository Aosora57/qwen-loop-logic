"""T4C/T4P standby experiment. Fixed B0, a zero-output rank-8 residual, K2-only training.

Use RecurStudy/run_on_card.py INDEX attention/residual_preserve.py
--run-id RUN --arm T4C --seed 42 --deterministic [--smoke | --eval].
"""
import argparse
import gc
import math
import os
from pathlib import Path
import random
import re
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from attention import decision_train as dt, frozen_sweep as sweep
from attention_model import _exact_matmul
from common import loss
from rank_audit import read, report, require, sha
import gpu_policy

RANK, LR, STEPS, LIMIT = 8, 1e-4, 267, 2350
ARMS = {arm: dict(dt.ARMS["E0"], budgets=[1,2], joint_budgets=[2], selection_budget=2,
                  rank=RANK, residual_input=which, window=dict(start=6,end=9,calls=2))
        for arm,which in (("T4C","second"), ("T4P","first"))}


class Residual(dt.Decision):
    """No route through P for K1. Only A and B are trainable."""

    def __init__(self,lm,arm):
        super().__init__(lm,"B0")
        self.base.requires_grad_(False).eval()
        self.spec, self.arm = ARMS[arm], arm
        opts = dict(device=self.base.lm_head.weight.device,dtype=torch.float32)
        self.A = nn.Parameter(torch.empty(RANK,self.hidden_size,**opts))
        self.B = nn.Parameter(torch.zeros(self.hidden_size,RANK,**opts))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.observe = None

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def correct(self,h0,h1,second,ends):
        with _exact_matmul(h1.device):
            h = h1.float()
            u = second.float()-h if self.arm=="T4C" else h-h0.float()
            delta = F.linear(F.linear(u,self.A),self.B)
            result = (h+delta).to(h1.dtype)
            if self.observe is not None:
                self.observe(h-h0.float(),second.float()-h,h,delta,result.float()-h,ends)
            return result

    def forward(self,x,positions,k=1):
        if k==1:
            return super().forward(x,positions,1)
        require(k==2,"Only K1/K2 supported")
        core = self.base.model
        ends = positions[:,-1]
        with torch.no_grad():
            h = core.embed_tokens(x)
            pos = torch.arange(x.shape[1],device=x.device)[None]
            pe = core.rotary_emb(h,position_ids=pos)
            h0 = self.segment(h,0,6,pe,pos)
            h1 = self.segment(h0,6,10,pe,pos)
            # T4P also executes this pass. The projection input is the sole contrast.
            second = self.segment(h1,6,10,pe,pos)
        corrected = self.correct(h0,h1,second,ends)
        # Frozen suffix weights must still pass the loss gradient to the projection.
        h = self.segment(corrected,10,28,pe,pos)
        last = core.norm(h[torch.arange(len(x),device=x.device),ends])
        with torch.autocast(device_type=x.device.type,enabled=False):
            return last.float() @ self.base.lm_head.weight[32:36].float().T


def frozen_equal(checkpoint,source):
    trained = torch.load(checkpoint,map_location="cpu",weights_only=True)
    original = torch.load(source,map_location="cpu",weights_only=True)
    require(set(trained)==set(original)|{"A","B"},"Unexpected checkpoint keys")
    for key,v in original.items():
        require(v.dtype==trained[key].dtype and torch.equal(v,trained[key]),f"Frozen tensor changed: {key}")
    return True


@torch.no_grad()
def probe(net,valid,base,initial=False):
    """Full dev, valid tokens only. Diagnostics are outside timed train/eval."""
    device = valid[1].device
    stats = torch.zeros(7,dtype=torch.float64,device=device)

    def observe(first,second,h,delta,effective,ends):
        valid_tokens = (torch.arange(h.shape[1],device=device)[None] <= ends[:,None])
        for i,t in enumerate((first,second,h,delta,effective)):
            stats[i] += (t.square().sum(-1)*valid_tokens).sum(dtype=torch.float64)
        stats[5] += ((effective!=0).sum(-1)*valid_tokens).sum()
        stats[6] += valid_tokens.sum()*h.shape[-1]

    z1 = dt.predict(net,valid,1)[0]
    ref = torch.as_tensor(base,device=device)
    require(torch.equal(z1,ref),"K1 changed from original B0")
    prev,net.observe = net.observe,observe
    try:
        z2 = dt.predict(net,valid,2)[0]
    finally:
        net.observe = prev
    first,second,h,delta,effective,changed,n = stats.tolist()
    require(n==valid[2]*net.hidden_size and torch.isfinite(stats).all().item(),"Invalid hidden-state probe")
    diff = z2-ref
    info = dict(k1_exact=True,k2_exact=torch.equal(z2,ref),valid_tokens=valid[2],
                first_rms=math.sqrt(first/n),second_rms=math.sqrt(second/n),delta_rms=math.sqrt(delta/n),
                effective_rms=math.sqrt(effective/n),relative_drift=math.sqrt(effective/max(h,1e-30)),
                changed_element_fraction=changed/n,logit_max_abs=float(diff.abs().max()),
                logit_rms=float(diff.square().mean().sqrt()),
                changed_answers=int((z2.argmax(1)!=ref.argmax(1)).sum()),
                k1=dt.score(z1,valid[1]),k2=dt.score(z2,valid[1]))
    if initial:
        require(info["k2_exact"] and delta==effective==0,"K2 must start at B0")
    return info,z2.cpu()


def configuration(args,net,info,nt,source):
    extra = net.A.numel()+net.B.numel()
    require([k for k,p in net.named_parameters() if p.requires_grad]==["A","B"],"Unexpected trainable tensors")
    total = sum(p.numel() for p in net.parameters())
    hp = dict(dt.tr.HYPER,lr=LR,epochs=1,micro_scale=args.micro_scale,microbatch_token_budget=LIMIT,
              optimizer_fused=net.A.is_cuda,budget_sampling="fixed K2",selection="fixed_epoch_1",
              initialization="A kaiming_uniform sqrt(5), B zero",residual_scale=1.)
    return dict(run_id=args.run_id,arm=args.arm,seed=args.seed,deterministic=True,smoke=args.smoke,short=False,
                gate_path="P0",arm_spec=net.spec,**net.spec,mode="causal",params=total,base_params=total-extra,
                new_params=extra,trainable_params=extra,trainable_tensors=2,new_param_names=["A","B"],
                tied_embeddings=True,frozen_backbone=True,hyperparameters=hp,initialization=source,
                data=dict(train=12126,dev=1562,test=1594,train_tokens=nt,manifest=info["data_manifest"]),
                **{k:v for k,v in info.items() if k!="data_manifest"})


def update(net,ds,b,opt,scheduler,scale):
    batches,y,_ = ds
    x,pos,ix = batches[b]
    size = max(1,int(scale*LIMIT)//x.shape[1])
    opt.zero_grad(set_to_none=True)
    total = 0.
    for start in range(0,len(ix),size):
        sel = slice(start,start+size)
        with dt.autocast_ctx(x.device):
            z = net(x[sel],pos[sel],2)
            value = loss(z,y[ix[sel]]).sum()/len(ix)
        total += float(value.detach())
        require(math.isfinite(total),"Nonfinite objective")
        value.backward()
    grads = {k:float(getattr(net,k).grad.abs().max()) for k in ("A","B")}
    norm = torch.nn.utils.clip_grad_norm_([net.A,net.B],dt.tr.HYPER["grad_clip"],error_if_nonfinite=True)
    opt.step()
    scheduler.step()
    return total,grads,float(norm)


def train(net,ds,cfg,out):
    bs,y,nt = ds
    scale = cfg["hyperparameters"]["micro_scale"]
    opt = torch.optim.AdamW([net.A,net.B],lr=LR,weight_decay=dt.tr.HYPER["weight_decay"],fused=net.A.is_cuda)
    scheduler = dt.tr._scheduler(opt,STEPS)
    order = list(range(len(bs)))
    random.Random(cfg["seed"]).shuffle(order)
    if cfg["smoke"]:
        order = order[:2]
    require(len(order)==(2 if cfg["smoke"] else STEPS),"Unexpected number of batches")
    start_params = {k:getattr(net,k).detach().clone() for k in ("A","B")}
    gradients = []
    rows = tokens = 0
    total = 0.
    net.train()
    dt.sync(y.device,reset=True)
    started = time.perf_counter()
    for step,b in enumerate(order,1):
        value,g,norm = update(net,ds,b,opt,scheduler,scale)
        gradients.append(dict(**g,norm=norm))
        total += value*len(bs[b][2])
        rows += len(bs[b][2])
        tokens += 32*bs[b][0].numel()
        if step in (1,2,10,80,160,240,STEPS):
            print(cfg["arm"],"step",step,"loss",total/rows,"gradients",g,"peak",dt.peak(y.device),flush=True)
    dt.sync(y.device)
    seconds = round(time.perf_counter()-started,3)
    peak = dt.peak(y.device)
    delta = {k:float((getattr(net,k).detach()-v).abs().max()) for k,v in start_params.items()}
    maxima = {k:max(row[k] for row in gradients) for k in delta}
    require(gradients[0]["A"]==0 and gradients[0]["B"]>0 and
            all(0 < v < math.inf for v in [*delta.values(),*maxima.values()]),"Disconnected projection")
    require(all(p.grad is None and not p.requires_grad for p in net.base.parameters()),"Base received gradients")
    require(cfg["smoke"] or rows==len(y)==12126,"Incomplete epoch")
    dt.tr.save_state(net,out/"best.pt")
    record = dict(epoch=1,budget_hist=[0,0,len(order),0,0],loss=total/rows,n=rows,seconds=seconds,
                  peak=peak,layer_tokens=tokens)
    sunk = cfg["initialization"]["cost"]
    cost = dict(b0=sunk,increment=dict(seconds=seconds,layer_tokens=tokens),
                training_total=dict(seconds=round(sunk["seconds"]+seconds,3),layer_tokens=sunk["layer_tokens"]+tokens))
    return dict(**{k:cfg[k] for k in ("arm","run_id","seed","smoke","short","gate_path","deterministic",
                "params","new_params","base_params","trainable_params","head","initialization")},
                updates=len(order),selection_k=2,chosen=None if cfg["smoke"] else 1,train_tokens=nt,
                total_seconds=seconds,peak_gib=peak,layer_tokens=tokens,micro_scale=scale,device=str(y.device),
                history=[record],cost=cost,gradients=gradients,new_param_delta=delta,new_param_grads=maxima,
                ba_frobenius=float((net.B.detach()@net.A.detach()).norm()))


def evaluate(args,out,info,net,rows,valid,base,checkpoint,expected):
    cfg,meta = read(out/"config.json"),read(out/"train.json")
    for k in ("initialization","arm_spec","hyperparameters","trainable_params","frozen_backbone"):
        require(cfg[k]==expected[k], f"Evaluation mismatch: {k}")
    report._expect(meta,updates=STEPS,chosen=1,selection_k=2,initialization=expected["initialization"],
                   frozen_equal=True,reload_max_diff=0.,smoke=False,short=False)
    frozen_equal(out/"best.pt",checkpoint)
    ev = dt.evaluate(args,out,info,net,rows,valid)
    after,z = probe(net,valid,base)
    with np.load(out/"dev.npz",allow_pickle=False) as data:
        logits = data["logits"]
    require(np.array_equal(logits[:,0],base) and np.array_equal(logits[:,1],z.numpy()) and
            after==meta["after"],"Reloaded logits or endpoint probe mismatch")
    ev.update(train_sha256=sha(out/"train.json"),dev_sha256=sha(out/"dev.npz"),
              frozen_equal=True,after=after,initialization=expected["initialization"])
    dt.tr.save_json(out/"eval_dev.json",ev)
    return ev


def run(args):
    require(getattr(gpu_policy.select,"active",False),"Use RecurStudy/run_on_card.py")
    require(args.deterministic and 0 <= args.seed < 2**32 and 0 < args.micro_scale <= 1,
            "Expected --deterministic, valid seed and scale")
    require(all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",s) for s in (args.source_run,args.run_id))
            and args.run_id not in {args.source_run,"reference"},"Invalid run ID")
    out = dt.tr.run_dir(args.run_id,args.arm,args.seed)
    require(out.resolve()==out and out.exists()==args.eval,"Existing or missing output")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(False)
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one CUDA GPU")
    gib = torch.cuda.get_device_properties(device).total_memory/2**30
    require(args.micro_scale <= (.25 if gib<20 else .5 if gib<26 else 1.),"Reduce micro-scale for both arms")
    folder,source_cfg,resource,rows,arrays,base = sweep.source(args.source_run,args.seed)
    checkpoint = folder/"best.pt"
    info = dt.provenance(device,dt.ARMS["B0"])
    dt._check_provenance(source_cfg,info)
    for path in (Path(__file__).resolve(),HERE/"frozen_sweep.py"):
        info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = sha(path)
    info["precision"].update(residual="float32",residual_add="float32")
    source = dict(run_id=args.source_run,arm="B0",seed=args.seed,chosen=resource["chosen"],
                  sha256=resource["sha256"],cost=dict(seconds=resource["train_seconds"],
                                                       layer_tokens=resource["layer_tokens"]))
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    valid = dt.make_batches(rows,tok,device)
    require(np.array_equal(valid[1].cpu().numpy(),arrays["gold"]),"Dev labels changed")
    if not args.eval:
        dt.reload_model(dt.Decision(lm,"B0"),checkpoint)
    net = Residual(lm,args.arm).to(device)
    cfg = configuration(args,net,info,2492412,source)
    require(cfg["trainable_params"]==16384 and cfg["base_params"]==596049920,"Wrong model size")
    if args.eval:
        return evaluate(args,out,info,net,rows,valid,base,checkpoint,cfg)
    before,_ = probe(net,valid,base,initial=True)
    print("K1, K2 initially equal B0",before,flush=True)
    train_rows = dt.tr.load_chinese_splits()[0]
    ds = dt.make_batches(train_rows,tok,device)
    require(len(ds[0])==STEPS and ds[2]==2492412 and sum(x.numel() for x,_,_ in ds[0])==2499425,
            "Unexpected training batches")
    out.mkdir(parents=True,exist_ok=False)
    dt.tr.save_json(out/"config.json",cfg)
    meta = train(net,ds,cfg,out)
    after,final = probe(net,valid,base)
    require(args.smoke or (after["effective_rms"]>0 and not after["k2_exact"]),"No effective K2 update")
    meta.update(before=before,after=after,frozen_equal=frozen_equal(out/"best.pt",checkpoint))
    if not args.smoke:
        meta["history"][0].update(dev=after["k2"],selected=True)
    del net,lm,ds
    gc.collect()
    torch.cuda.empty_cache()
    _,fresh = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    loaded = dt.reload_model(Residual(fresh,args.arm).to(device),out/"best.pt")
    check,z = probe(loaded,valid,base)
    require(torch.equal(final,z) and check==after,"Strict reload failed")
    meta.update(eval_budgets=[1,2],reload_max_diff=0.,state_dict_keys_match=True,reloaded=check,
                checkpoint_sha256=sha(out/"best.pt"),config_sha256=sha(out/"config.json"))
    dt.tr.save_json(out/"train.json",meta)
    print(out,"after",after,"cost",meta["cost"],flush=True)
    return meta


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",required=True,choices=list(ARMS))
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--source-run",default="decision01")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--micro-scale",type=float,default=1.)
    parser.add_argument("--deterministic",action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--eval",action="store_true")
    run(parser.parse_args())
