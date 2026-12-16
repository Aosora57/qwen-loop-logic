"""One isolated V3D probe. Only the FP32 reasoning-token AdamW group uses 5x LR."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from attention import latent_token_train as base
from attention.latent_token_train import require,sha

MULTIPLIER = 5
SOURCE = str(Path(__file__).resolve().relative_to(base.dt.tr.ROOT))
CONFIG = dict(token_lr=5e-5,token_lr_multiplier=MULTIPLIER,token_optimizer_group=1)


def check_args(args):
    expected = "latent_lr5smoke01" if args.smoke else "latent_lr5_01"
    require(args.run_id==expected and args.arm=="V3D" and args.seed==42 and args.micro_scale==1.
            and args.deterministic and not (args.smoke and args.eval),"Expected the isolated V3D seed 42 run")


def provenance(device,spec):
    info = base.provenance(device,spec)
    info["source_sha256"][SOURCE] = sha(Path(__file__))
    return info


def reference(cfg,path):
    old = json.loads((path/"config.json").read_text("utf8"))
    train = json.loads((path/"train.json").read_text("utf8"))
    original = "latent_smoke01" if cfg["smoke"] else "latent_token01"
    # Compare the unmodified 1x recipe before adding the learning-rate settings.
    expected = dict(cfg,run_id=original,environment=old["environment"],
                    source_sha256={k:v for k,v in cfg["source_sha256"].items() if k!=SOURCE})
    require(old==expected and cfg["source_sha256"][SOURCE]==sha(Path(__file__)),
            "Original V3D configuration or initialization differs")
    digest = sha(path/"config.json")
    require(train["config_sha256"]==digest and train["initialization"]==cfg["initialization"]
            and len(train["steps"])==train["updates"]==cfg["hyperparameters"]["schedule_steps"]
            and all(train[k]==old[k] for k in ("seed","arm","run_id","smoke")),
            "Missing or inconsistent 1x training trace")
    return dict(run_id=original,config_sha256=digest,train_sha256=sha(path/"train.json"),
                initial_sha256=old["initialization"]["sha256"]),train["steps"][0]


def training_state(net,device):
    params,master,opt,index = base.training_state(net,device)
    require(index is not None and len(opt.param_groups)==1 and net.arm=="V3D","Expected one V3D token tensor")
    group = opt.param_groups[0]
    require(group["lr"]==1e-5 and group["params"][index] is master[index],"Wrong master ordering")
    # Keep the original master ordering intact for clipping and the per-tensor copy.
    group["params"] = master[:index]+master[index+1:]
    opt.add_param_group(dict(params=[master[index]],lr=CONFIG["token_lr"]))
    require(len({id(p) for g in opt.param_groups for p in g["params"]})==len(master)
            and all(group[k]==opt.param_groups[1][k] for k in opt.defaults if k!="lr"),
            "Parameter group overlap or optimizer drift")
    return params,master,opt,index


def compare_first(entry,original,init):
    require(original["step"]==1 and all(entry[k]==original[k] for k in
            ("batch","budgets","width","microbatches","lr","loss","grad_norm","token_grad","token_grad_clipped")),
            "First batch, loss or gradients changed before the LR intervention")
    ratio,relative = [],[]
    for delta,old,norm in zip(entry["token_update"],original["token_update"],init["row_norm"],strict=True):
        require(old>0 and norm>0 and math.isclose(delta/old,MULTIPLIER,rel_tol=.01),
                "First token update inconsistent with 5x LR")
        ratio.append(delta/old)
        relative.append(delta/norm)
    require(len(ratio)==8,"Expected eight independent token rows")
    return dict(token_update_ratio=ratio,token_relative_delta=relative)


def check_trace(train,cfg,first):
    require(train["initialization"]==cfg["initialization"] and len(train["steps"])==
            train["updates"]==cfg["hyperparameters"]["schedule_steps"],"Incomplete LR trace")
    for i,entry in enumerate(train["steps"],1):
        require(entry["step"]==i and entry["lr"]>0 and math.isclose(
                entry["token_lr"],entry["lr"]*MULTIPLIER,rel_tol=1e-12),"Unexpected token LR")
    step = train["steps"][0]
    check = compare_first(step,first,cfg["initialization"])
    require(all(step[k]==v for k,v in check.items()),"First update evidence changed")


def runner():
    """Load the frozen training loop privately. Shared imports retain their original bindings."""
    spec = importlib.util.spec_from_file_location("_v3_lr5_private",base.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first = {}
    original_evaluate = module.evaluate

    def configuration(args,net,info,nt):
        check_args(args)
        cfg = base.configuration(args,net,info,nt)
        name = "latent_smoke01" if args.smoke else "latent_token01"
        path = base.dt.tr.run_dir(name,args.arm,args.seed)
        ref,step = reference(cfg,path)
        first.clear()
        first.update(step)
        cfg["hyperparameters"].update(CONFIG)
        cfg["lr_reference"] = ref
        return cfg

    def update(net,ds,batch,budgets,shape,state,scheduler):
        opt = state[2]
        main,token = opt.param_groups
        lr = token["lr"]
        require(token["params"][0] is state[1][state[3]] and
                math.isclose(lr,main["lr"]*MULTIPLIER,rel_tol=1e-12),"Token optimizer drift")
        initial = scheduler.last_epoch==0
        if initial:
            init = base.initialization(net)
        entry = base.update(net,ds,batch,budgets,shape,state,scheduler)
        entry["token_lr"] = lr
        if initial:
            matched = dict(entry,batch=batch,budgets=budgets,**shape)
            entry.update(compare_first(matched,first,init))
            print("verified first token step",entry["token_update_ratio"],"lr",lr,flush=True)
        return entry

    def evaluate(args,out,info,net,dev,valid):
        cfg = configuration(args,net,info,2492412)
        check_trace(json.loads((out/"train.json").read_text("utf8")),cfg,first)
        return original_evaluate(args,out,info,net,dev,valid)

    module.provenance = provenance
    module.configuration = configuration
    module.training_state = training_state
    module.update = update
    module.evaluate = evaluate
    return module


def run(args):
    check_args(args)
    return runner().run(args)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=["V3D"],required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--micro-scale",type=float,default=1.)
    parser.add_argument("--deterministic",action="store_true",required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--eval",action="store_true")
    run(parser.parse_args())
