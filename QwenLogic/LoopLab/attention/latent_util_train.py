"""V4-1/2 paired full fine-tuning and independent dev evaluation on physical card 3 or 4."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__=="__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from attention import latent_token_train as base
from attention.latent_token_train import dt, require, sha, save_json, tensor_sha
from attention.latent_util_model import UtilModel, ARMS


def provenance(device,spec):
    info = base.provenance(device,spec)
    for name in ("latent_util_train.py","latent_util_model.py"):
        path = HERE/name
        info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = sha(path)
    return info


def classifier(net):
    return {} if net.classifier is None else dict(net.classifier.named_parameters())


def hashes(net):
    return {name:tensor_sha(p) for name,p in classifier(net).items()}


def configuration(args,net,info,nt):
    spec = net.spec
    net.check_tied()
    names = dt.tr._new_param_names(net)
    extra = (["reasoning_tokens"] if net.n_tokens else [])+["classifier."+n for n in classifier(net)]
    require(names==extra and all(p.dtype==torch.float32 and p.requires_grad for p in classifier(net).values()),
            "Unexpected additional parameters")
    total = sum(p.numel() for p in net.parameters())
    backbone = sum(p.numel() for p in net.base.parameters())
    require(total-backbone==net.n_tokens*net.hidden_size+(4*(net.hidden_size+1) if classifier(net) else 0),
            "Invalid parameter count")
    init = (base.initialization(net) if net.n_tokens else
            dict(sha256=tensor_sha(net.initial_tokens),dtype="float32",mean=0.,std=0.,rms=0.,row_norm=[]))
    hp = dict(dt.tr.HYPER,micro_scale=args.micro_scale,optimizer_fused=info["environment"]["device"]=="cuda",
              microbatch_token_budget=base.compute.LIMIT,budget_sampling="independent K1,K3; mean loss",
              schedule_steps=2 if args.smoke else 801,selection_steps=[] if args.smoke else [267,534,801])
    return dict(run_id=args.run_id,arm=args.arm,seed=args.seed,smoke=args.smoke,short=False,
                deterministic=args.deterministic,gate_path="P0",mode="causal",arm_spec=spec,**spec,
                params=total,base_params=backbone,new_params=total-backbone,tied_embeddings=True,new_param_names=names,
                trainable_tensors=len(list(net.parameters())),projection_width=None,hyperparameters=hp,
                initialization=init,classifier_init=hashes(net),checkpoint=net.checkpoint,
                data=dict(train=12126,dev=1562,test=1594,train_tokens=nt,manifest=info["data_manifest"]),
                **{k:v for k,v in info.items() if k!="data_manifest"})


def objective(net,x,pos,y):
    shallow = net(x,pos,1)
    weight = net.spec["aux_weight"]
    if weight:
        deep,aux = net(x,pos,3,return_aux=True)
        ce = F.cross_entropy(aux,y,reduction="none")
    else:
        deep = net(x,pos,3)
        ce = deep.new_zeros(len(x))
    main = .5*(base.transfer.loss(shallow,y)+base.transfer.loss(deep,y))
    return main+weight*ce,ce


def update(net,ds,batch,budgets,shape,state,scheduler):
    params,master,opt,index = state
    x,pos,ix = ds[0][batch]
    require(budgets==[1,3],"Expected K1/K3")
    opt.zero_grad(set_to_none=True)
    net.zero_grad(set_to_none=True)
    total,aux,start = 0.,0.,0
    lr = opt.param_groups[0]["lr"]
    for part in shape["microbatches"]:
        sel = slice(start,start+part["n"])
        start = sel.stop
        with dt.autocast_ctx(x.device):
            values,ce = objective(net,x[sel],pos[sel],ds[1][ix[sel]])
            value = values.sum()/len(ix)
        total += float(value.detach())
        aux += float(ce.detach().sum())/len(ix)
        require(math.isfinite(total),"Nonfinite loss")
        value.backward()
        del values,ce,value
    require(start==len(ix),"Microbatch schedule drift")
    with torch.no_grad():
        z = net.reasoning_tokens
        old = z.clone()
        head = classifier(net)
        before = {name:p.clone() for name,p in head.items()}
        by_id = {id(p):m for p,m in zip(params,master,strict=True)}
        for p,m in zip(params,master,strict=True):
            require(p.grad is not None,"Disconnected trainable parameter")
            m.grad = p.grad.float()
            p.grad = None
        def gradients():
            return ([] if index is None else base.norms(master[index].grad),
                    {n:float(by_id[id(p)].grad.norm()) for n,p in head.items()})
        raw,head_raw = gradients()
        norm = torch.nn.utils.clip_grad_norm_(master,dt.tr.HYPER["grad_clip"],error_if_nonfinite=True)
        clipped,head_clip = gradients()
        opt.step()
        scheduler.step()
        base.copy_back(params,master)
        opt.zero_grad(set_to_none=True)
        require(torch.equal(z,net.initial_tokens if index is None else master[index]) and
                all(torch.equal(p,by_id[id(p)]) for p in head.values()),"FP32 master mismatch")
        moved = {n:float((p-before[n]).norm()) for n,p in head.items()}
        cost = base.compute.costs(shape,budgets)
        return dict(loss=total,grad_norm=float(norm),lr=lr,aux_ce=aux,
                    token_grad=raw,token_grad_clipped=clipped,token_update=base.norms(z-old),
                    token_bf16_changed=base.changed(z,old),classifier_grad=head_raw,
                    classifier_grad_clipped=head_clip,classifier_update=moved,
                    classifier_sha256=hashes(net) if scheduler.last_epoch in (2,267,534,801) else {},
                    recompute_layer_tokens=cost["layer_tokens"] if net.checkpoint else 0,
                    recompute_flops=cost["forward_flops"] if net.checkpoint else 0)


@torch.no_grad()
def aux_scores(net,ds,expected):
    net.eval()
    z = torch.empty_like(expected)
    scores = torch.empty_like(expected)
    with dt.autocast_ctx(ds[1].device):
        for x,pos,ix in ds[0]:
            for j,k in enumerate(net.spec["budgets"]):
                native,aux = net(x,pos,k,return_aux=True)
                scores[ix,j],z[ix,j] = native,aux
    require(torch.equal(expected,scores) and torch.isfinite(z).all(),"Auxiliary replay mismatch")
    return z


def summarize(meta,net,before):
    meta["checkpoint"] = net.checkpoint
    for key in ("recompute_layer_tokens","recompute_flops"):
        meta[key] = sum(s[key] for s in meta["steps"])
    for row in meta["history"]:
        row["classifier_sha256"] = meta["steps"][row["end_step"]-1]["classifier_sha256"]
    for name,p in classifier(net).items():
        grad = max(s["classifier_grad_clipped"][name] for s in meta["steps"])
        moved = float((p.detach()-before[name]).norm())
        require(grad>0 and moved>0 and math.isfinite(moved),"Classifier did not learn")
        meta["new_param_grads"]["classifier."+name] = grad
        meta["new_param_delta"]["classifier."+name] = moved
    return meta


@torch.no_grad()
def smoke_reload(net,valid,meta,out,factory):
    ks = net.spec["budgets"]
    def scores(model):
        return torch.stack([dt.predict(model,valid,k)[0] for k in ks],dim=1)
    expected = scores(net)
    loaded = dt.reload_model(factory(),out/"best.pt")
    require(torch.equal(scores(loaded),expected) and hashes(loaded)==hashes(net) and
            tensor_sha(loaded.initial_tokens)==meta["initialization"]["sha256"] and
            base.token_stats(loaded)==meta["history"][-1]["tokens"],"Smoke reload drift")
    if net.spec["aux_weight"]:
        require(torch.equal(aux_scores(loaded,valid,expected),aux_scores(net,valid,expected)),"Aux reload drift")
        meta["aux_reload_max_diff"] = 0.
    effect,_ = base.initial_effect(loaded,valid,ks[-1],expected[:,-1])
    if net.n_tokens:
        require(max(meta["history"][-1]["tokens"]["bf16_changed"])>0,"No BF16 token update")
    meta.update(eval_budgets=ks,reload_max_diff=0.,state_dict_keys_match=True,initial_effect=effect)


def evaluate(original,args,out,info,net,dev,valid):
    require(not (out/"aux_dev.npz").exists(),"Auxiliary scores exist")
    trace = json.loads((out/"train.json").read_text("utf8"))
    with TemporaryDirectory(dir=out) as tmp:
        draft = Path(tmp)
        for f in ("config.json","train.json","best.pt","candidates.npz"):
            (draft/f).symlink_to((out/f).resolve())
        meta = original(args,draft,info,net,dev,valid)
        require(hashes(net)==trace["history"][trace["chosen"]-1]["classifier_sha256"],"Classifier drift")
        meta.update(classifier_sha256=hashes(net),checkpoint=net.checkpoint)
        files = ["dev.npz","initial.npz"]
        if net.spec["aux_weight"]:
            with np.load(draft/"dev.npz",allow_pickle=False) as inp:
                expected = torch.from_numpy(inp["logits"]).to(valid[1].device)
                aux = aux_scores(net,valid,expected)
                with (draft/"aux_dev.npz").open("xb") as fp:
                    np.savez_compressed(fp,ids=inp["ids"],gold=inp["gold"],logits=aux.cpu().numpy())
            meta.update(aux_dev_sha256=sha(draft/"aux_dev.npz"),
                        aux_scores={str(k):dt.score(aux[:,k-1],valid[1]) for k in net.spec["budgets"]})
            files.append("aux_dev.npz")
        save_json(draft/"eval_dev.json",meta)
        for name in files+["eval_dev.json"]:
            os.link(draft/name,out/name)
    return meta


def runner(checkpoint=False):
    """Same private-module pattern as latent_lr_probe. Preserve the V3 epoch and selection code."""
    spec = importlib.util.spec_from_file_location("_v4_util_private",base.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_train,original_eval = module.train,module.evaluate

    def train(net,ds,valid,cfg,out):
        before = {n:p.detach().clone() for n,p in classifier(net).items()}
        return summarize(original_train(net,ds,valid,cfg,out),net,before)

    def model(lm,arm,seed):
        return UtilModel(lm,arm,seed,checkpoint=checkpoint)

    def validate(ds):
        base.validate_batches(ds)
        require(all((pos[:,-1]>=16).all() for _,pos,_ in ds[0]),"Fewer than eight pre-suffix rows")

    module.ARMS,module.TRAIN_ARMS,module.LatentModel = ARMS,tuple(ARMS),model
    module.provenance,module.configuration,module.validate_batches = provenance,configuration,validate
    module.update,module.train,module.smoke_reload = update,train,smoke_reload
    module.evaluate = lambda *args:evaluate(original_eval,*args)
    return module


def run(args):
    require(args.seed==42 and args.micro_scale==1. and args.deterministic and not(args.eval and args.smoke),
            "Expected deterministic seed 42, original microbatch size")
    return runner(args.checkpoint).run(args)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--arm",required=True,choices=ARMS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--micro-scale",type=float,default=1.)
    p.add_argument("--deterministic",required=True,action="store_true")
    p.add_argument("--checkpoint",action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--eval",action="store_true")
    run(p.parse_args())
