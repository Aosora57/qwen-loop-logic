"""U4B/C. Conditional full fine-tuning of the exact frozen replay branches, seed 42."""
import argparse
import gc
import os
from pathlib import Path
import random
import re
import sys

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import loop_replay as replay
from rank_audit import read, report, require, sha

joint,dt = replay.joint,replay.dt
BRANCH = {"U4B":"attn","U4C":"ffn"}


def spec(arm,basis):
    branch = BRANCH[arm]
    extra = max(p["k"] for p in replay.plan("split",basis).values() if p.get("branch")==branch)
    require(extra>3,"Expected a separate extrapolation budget")
    return dict(joint.ARMS["T1C"],branch=branch,budgets=[1,2,3,extra],extrapolation_k=extra)


class Branch(replay.Replay):
    """Keep the S4J training objective inherited via ShortJoint.arm."""
    def __init__(self,lm,arm,basis):
        super().__init__(lm)
        self.spec = spec(arm,basis)

    def forward(self,x,positions,k):
        require(k in self.spec["budgets"],"Unregistered budget")
        return super().forward(x,positions,dict(k=k,branch=self.spec["branch"]))[0]


def batch_shapes(ds):
    return [list(x.shape) for x,_,_ in ds[0]]


def sources():
    return {str(p.relative_to(dt.tr.ROOT)):sha(p) for p in
            (HERE/"short_joint.py",HERE/"loop_replay.py",Path(__file__).resolve())}


@torch.no_grad()
def measure(net,ds):
    # Use the replay model's own call-count hooks on these same layers.
    basis = replay.cost_basis(net.base.config,batch_shapes(ds))
    probe = replay.Replay(net.base).eval()
    costs = {}
    with dt.autocast_ctx(ds[1].device):
        for k in net.spec["budgets"]:
            plan = dict(k=k,branch=net.spec["branch"])
            visits = replay.count_calls(probe,ds[0][0],plan,None)
            costs[str(k)] = replay.costs(visits,basis,ds[2])
    net.train(net.training)
    return costs


def training_cost(costs,basis,nt):
    endpoints = [replay.costs(costs[k]["visits"],basis,nt) for k in ("1","3")]
    keys = ("attn_calls","ffn_calls","attn_tokens","ffn_tokens","valid_attn_tokens","valid_ffn_tokens","macs")
    out = {key:sum(c[key] for c in endpoints) for key in keys}
    out.update(full_layer_tokens=56*basis["padded_tokens"],partial_layer_tokens=8*basis["padded_tokens"],
               approx_train_flops=6*out["macs"])
    return out


def train(net,ds,valid,cfg,out):
    # Same optimizer, batch shuffle, microbatch partition, objective and checkpoint rule as T1C.
    meta = joint.train(net,ds,valid,cfg,out)
    rng = random.Random(cfg["seed"])
    shapes = cfg["train_shapes"]
    for row in meta["history"]:
        order = list(range(len(shapes)))
        rng.shuffle(order)
        if cfg["smoke"]:
            order = order[:2]
        nt = sum(int((ds[0][i][1][:,-1]+1).sum()) for i in order) if cfg["smoke"] else ds[2]
        basis = replay.cost_basis(net.base.config,[shapes[i] for i in order])
        cost = training_cost(cfg["dev_costs"],basis,nt)
        require(row["layer_tokens"]==cost["full_layer_tokens"]+cost["partial_layer_tokens"],
                "Scheduled depth disagrees with measured visits")
        row.update(cost=cost,valid_tokens=nt)
    meta.update(train_cost={k:sum(row["cost"][k] for row in meta["history"])
                            for k in meta["history"][0]["cost"] if not k.endswith("_calls")},
                selection_only_k3=True)
    return meta


def verify_eval(out,valid,net,meta):
    with np.load(out/"dev.npz",allow_pickle=False) as d:
        z = d["logits"]
    joint.verify_single(net,valid,torch.from_numpy(z[:,0]),meta)
    t = read(out/"train.json")
    row = t["history"][t["chosen"]-1]
    score = dt.score(torch.as_tensor(z[:,2].copy(),device=valid[1].device),valid[1])
    require(row["epoch"]==t["chosen"] and row["selected"] and score==row["dev"],"Selected K3 mismatch")
    meta.update(exact_selected_k3=True,train_sha256=sha(out/"train.json"),dev_sha256=sha(out/"dev.npz"))
    dt.tr.save_json(out/"eval_dev.json",meta)
    return meta


def run(args):
    require(args.deterministic and args.micro_scale==1. and args.seed==42,"Expected matched U4 protocol")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",args.run_id) and
            args.run_id not in ("t101","transfer01","decision01","reference"),"New run ID required")
    out = dt.tr.run_dir(args.run_id,args.arm,args.seed)
    require(out.resolve()==out and out.exists()==args.eval,"Existing or missing output")
    device = replay.setup(args.seed)
    require(torch.cuda.get_device_properties(device).total_memory/2**30>=26,"Matched micro-scale needs a larger GPU")
    info = joint.transfer.provenance(device,joint.ARMS["T1C"])
    info["source_sha256"].update(sources())
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    train_rows,dev,_ = dt.tr.load_chinese_splits()
    dt.check_dev(dev)
    valid = dt.make_batches(dev,tok,device)
    basis = replay.cost_basis(lm.config,batch_shapes(valid))
    require(basis["padded_tokens"]==328887 and valid[2]==323547,"Unexpected dev batching")
    net = Branch(lm,args.arm,basis).to(device)
    costs = measure(net,valid)
    cfg = joint.configuration(args,net,info,2492412)
    cfg.update(dev_shapes=batch_shapes(valid),dev_costs=costs)
    if args.eval:
        saved = read(out/"config.json")
        for k in ("arm_spec","dev_shapes","dev_costs","hyperparameters","data"):
            require(cfg[k]==saved[k],f"Unmatched {k}")
        meta = dt.evaluate(args,out,info,net,dev,valid)
        meta["dev_costs"] = costs
        return verify_eval(out,valid,net,meta)
    ds = dt.make_batches(train_rows,tok,device)
    cfg["train_shapes"] = batch_shapes(ds)
    require(ds[2]==2492412 and sum(x.numel() for x,_,_ in ds[0])==2499425
            and len(ds[0])*3==dt.EXPECTED_UPDATES,"Training batch mismatch")
    out.mkdir(parents=True,exist_ok=False)
    dt.tr.save_json(out/"config.json",cfg)
    print(args.arm,cfg["arm_spec"],"K3 measured calls",costs["3"]["attn_calls"],costs["3"]["ffn_calls"],
          "T1C logs scheduled depth only, actual split costs are in train.json",flush=True)
    meta = train(net,ds,valid,cfg,out)
    if args.smoke:
        before = [dt.predict(net,valid,k)[0].cpu() for k in cfg["budgets"]]
        del net,lm,ds
        gc.collect()
        torch.cuda.empty_cache()
        _,fresh = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
        loaded = dt.reload_model(Branch(fresh,args.arm,basis).to(device),out/"best.pt")
        for k,z in zip(cfg["budgets"],before,strict=True):
            require(torch.equal(dt.predict(loaded,valid,k)[0].cpu(),z),"Smoke reload mismatch")
        joint.verify_single(loaded,valid,before[0],meta)
        meta.update(eval_budgets=cfg["budgets"],reload_max_diff=0.,state_dict_keys_match=True)
    meta.update(checkpoint_sha256=sha(out/"best.pt"),config_sha256=sha(out/"config.json"))
    dt.tr.save_json(out/"train.json",meta)
    print(out,meta["updates"],meta["chosen"],meta["train_cost"],flush=True)
    return meta


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--arm",required=True,choices=BRANCH)
    parser.add_argument("--seed",type=int,default=42,choices=[42])
    parser.add_argument("--micro-scale",type=float,default=1.)
    parser.add_argument("--deterministic",action="store_true",required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--eval",action="store_true")
    run(parser.parse_args())
