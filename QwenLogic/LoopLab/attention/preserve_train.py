"""T2. One fixed epoch from the same-seed selected B0, with a fresh optimizer."""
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from attention import decision_train as dt, frozen_sweep as sweep, tree_distill as cache
from rank_audit import metrics, rank_scores, read, report, require, sha
from common import loss
import gpu_policy

LR, LIMIT, STEPS = 1e-6, 2350, 267
WINDOW = dict(sweep.plan())["w4_early_euler"]
ARMS = {"T2A": dict(dt.ARMS["B0"], joint_budgets=[1], window=None)}
ARMS.update({arm:dict(dt.ARMS["E0"], budgets=[1,2], joint_budgets=[1,2], selection_budget=2, window=WINDOW)
             for arm in ("T2B","T2C","T2D")})
ARMS["T3F"] = dict(ARMS["T2B"],window=dict(WINDOW,method="first_pass",alpha=[1.,.10]))
DIRECTION = dict(T3F="none", T2A="none", T2B="none", T2C="correct_B0_to_K1", T2D="correct_confident_K1_to_K2")


def backbone(lm, arm):
    if arm == "T3F":
        from attention.first_pass_replay import Replay

        class FirstPass(Replay):
            def forward(self,x,positions,k=1):
                require(k in (1,2), "Invalid T3F budget")
                return super().forward(x,positions,"B0" if k == 1 else "first10")

        net = FirstPass(lm, "B0")
    else:
        net = sweep.Frozen(lm, "B0")
    net.spec = ARMS[arm]
    net.window = net.spec["window"]
    return net


def source_hashes(arm):
    files = [HERE/"frozen_sweep.py", Path(__file__).resolve()]
    if arm == "T3F":
        files.append(HERE/"first_pass_replay.py")
    result = {str(path.relative_to(dt.tr.ROOT)):sha(path) for path in files}
    if arm == "T2C":
        result.update(cache.extra_sources())
    return result


def teacher_metrics(z, gold):
    values = rank_scores(z, gold)
    hit = values["rank"] == 1
    high = values["confidence"] > .99
    error = high & ~hit
    m = metrics(values)
    m.update(correct=int(hit.sum()), errors=int((~hit).sum()), trigger_fraction=float(hit.mean()),
             over99=int(high.sum()), wrong_over99=int(error.sum()),
             wrong_over99_share_of_errors=float(error.sum()/max(1,(~hit).sum())),
             confidence_minus_accuracy=m["confidence"]-m["top1"],
             wrong_over99_nll_share=float(values["nll"][error].sum()/max(1e-30,values["nll"].sum())))
    return m


def original_logits(path, rows):
    expected = cache.identity(rows)
    with np.load(path, allow_pickle=False) as data:
        for key, values in dict(**expected,orders=cache.perm.ORDERS).items():
            require(np.array_equal(data[key],values), f"Teacher alignment mismatch: {key}")
        z = data["position_logits"]
        require(z.dtype == np.float32 and z.shape == (len(rows),4,4) and np.isfinite(z).all(),
                "Invalid teacher scores")
        # No rotation averaging, risk filtering or soft labels from S5.
        return z[:,0,:].copy()


def teacher(cache_run, source_run, seed, rows, cfg, resource):
    folder = dt.tr.run_dir(cache_run,"B0",seed)
    path = folder/"teacher.npz"
    metadata = read(folder/"summary.json")
    hashes = resource["sha256"]
    ref = dict(checkpoint=hashes["best.pt"],config=hashes["config.json"],train=hashes["train.json"],
               chosen=resource["chosen"])
    report._expect(metadata, run_id=cache_run,source_run=source_run,seed=seed,split="train",arm="B0",
                   teacher=ref,n=len(rows),cache_sha256=sha(path),script_sha256=cache.extra_sources(),
                   orders=cache.perm.NAMES,temperature=1.)
    dt._check_provenance(cfg,metadata["provenance"])
    cost = metadata["costs"]["ABCD"]
    report._expect(cost,batch_count=STEPS,train_tokens=2492412,layer_tokens=2499425*28)
    z = original_logits(path,rows)
    stats = teacher_metrics(z,np.array([r["answer"] for r in rows]))
    return z, dict(cache_run=cache_run,cache_sha256=metadata["cache_sha256"],summary_sha256=sha(folder/"summary.json"),
                   teacher=ref,source="position_logits[:,0,:]",order="ABCD",split="train",metrics=stats,cost=cost,
                   cache_four_orders_seconds_including_tokenization=metadata["seconds_including_tokenization"],
                   cache_four_orders_layer_tokens=sum(v["layer_tokens"] for v in metadata["costs"].values()))


def configuration(args, net, info, nt, initialization, teacher_info):
    cfg = dt.configuration(args,net,info,nt)
    hp = cfg["hyperparameters"]
    hp.update(lr=LR,epochs=1,microbatch_token_budget=LIMIT,
              budget_sampling="fixed K1" if args.arm=="T2A" else "independent K1,K2; mean loss",
              aux_weight=.1 if args.arm in ("T2C","T2D") else 0.,temperature=1.,threshold=.8,
              direction=DIRECTION[args.arm],optimizer_reset=True,selection="fixed_epoch_1")
    cfg.update(initialization=initialization,teacher=teacher_info)
    return cfg


def objective(arm, z1, z2, gold, frozen=None):
    """Teacher and selector are detached. Untriggered items still count in the denominator."""
    require(arm in ARMS and (arm=="T2A") == (z2 is None) and (arm=="T2C") == (frozen is not None),
            "Incorrect endpoints or teacher")
    base = loss(z1,gold)
    if z2 is not None:
        base = .5*(base+loss(z2,gold))
    kl = torch.zeros_like(base)
    active = torch.zeros_like(gold,dtype=torch.bool)
    if arm in ("T2C","T2D"):
        source, student = (frozen,z1) if arm=="T2C" else (z1,z2)
        target = source.detach().float().softmax(-1)
        active = source.detach().argmax(-1) == gold
        if arm=="T2D":
            confidence,prediction = target.max(-1)
            active = (prediction == gold) & (confidence >= .8)
        kl = F.kl_div(student.float().log_softmax(-1),target,reduction="none").sum(-1)
    aux = .1*kl*active
    return base+aux, dict(base_loss=base,kl=kl,active=active,weighted_aux_loss=aux)


def optimizer(net, device):
    state = dt.training_state(net,device)
    opt = state[-1]
    require(not opt.state, "Expected new AdamW state")
    for group in opt.param_groups:
        group["lr"] = LR
    return state, dt.tr._scheduler(opt,STEPS)


def update(net, arm, dataset, b, teacher_z, scale, state, scheduler):
    bs,y,_ = dataset
    x,pos,ix = bs[b]
    params,master,opt = state
    net.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    size = max(1,int(LIMIT*scale)//x.shape[1])
    totals = {}
    for start in range(0,len(ix),size):
        s = slice(start,start+size)
        ids = ix[s]
        with dt.autocast_ctx(x.device):
            z1 = net(x[s],pos[s],1)
            z2 = None if arm=="T2A" else net(x[s],pos[s],2)
            frozen = None if teacher_z is None else teacher_z[ids]
            values, probes = objective(arm,z1,z2,y[ids],frozen)
            value = values.sum()/len(ix)
        require(math.isfinite(float(value.detach())), "Nonfinite objective")
        value.backward()
        for key,v in probes.items():
            totals[key] = totals.get(key,0.) + v.detach().double().sum()
    with torch.no_grad():
        for p,f in zip(params,master,strict=True):
            require(p.grad is not None, "Disconnected parameter")
            f.grad = p.grad.float()
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(master,dt.tr.HYPER["grad_clip"],error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        dt.tr._copy_master_weights(net,params,master)
        opt.zero_grad(set_to_none=True)
    return totals,float(norm)


def costs(cfg,seconds,tokens):
    sunk = cfg["initialization"]["cost"]
    cache_cost = cfg["teacher"]["cost"] if cfg["teacher"] else dict(seconds=0.,layer_tokens=0)
    def pair(s,t):
        return dict(seconds=round(s,4),layer_tokens=int(t))
    return dict(b0=sunk,increment=pair(seconds,tokens),cache_abcd=cache_cost,
                training_total=pair(sunk["seconds"]+seconds,sunk["layer_tokens"]+tokens),
                full_with_abcd=pair(sunk["seconds"]+seconds+cache_cost["seconds"],
                                    sunk["layer_tokens"]+tokens+cache_cost["layer_tokens"]))


def train(net, ds, valid, teacher_z, cfg, out):
    bs,y,nt = ds
    device,seed,arm,smoke = y.device,cfg["seed"],cfg["arm"],cfg["smoke"]
    scale = cfg["hyperparameters"]["micro_scale"]
    state,scheduler = optimizer(net,device)
    order = dt.tr._epoch_batches(len(bs),random.Random(seed),random.Random(2026+seed))
    if smoke:
        order = order[:2]
    require(len(order)==(2 if smoke else STEPS),"Unexpected optimizer steps")
    totals, rows, tokens = {},0,0
    net.train()
    dt.sync(device,reset=True)
    start = time.perf_counter()
    for j,(b,_) in enumerate(order,1):
        probes,norm = update(net,arm,ds,b,teacher_z,scale,state,scheduler)
        for key,v in probes.items():
            totals[key] = totals.get(key,0.)+v
        rows += len(bs[b][2])
        tokens += bs[b][0].numel()*(28 if arm=="T2A" else 60)
        if smoke or j in (1,10,80,160,240,STEPS):
            print(arm,"update",j,"loss",float((totals["base_loss"]+totals["weighted_aux_loss"])/rows),
                  "grad",norm,"active",float(totals["active"]/rows),"peak",dt.peak(device),flush=True)
    dt.sync(device)
    seconds = round(time.perf_counter()-start,3)
    aux = {k:float(v)/rows for k,v in totals.items()}
    require(all(math.isfinite(v) for v in aux.values()),"Nonfinite diagnostics")
    if not smoke:
        require(rows==len(y)==12126,"Incomplete pass")
        if cfg["teacher"]:
            require(int(totals["active"])==cfg["teacher"]["metrics"]["correct"],"Teacher mask mismatch")
    hist = [len(order) if k in cfg["budgets"] else 0 for k in range(5)]
    record = dict(epoch=1,budget_hist=hist,layer_tokens=tokens,seconds=seconds,peak=dt.peak(device),
                  aux=dict(n=rows,**aux),loss=aux["base_loss"]+aux["weighted_aux_loss"])
    # The endpoint is fixed before any development metrics are computed.
    dt.tr.save_state(net,out/"best.pt")
    if not smoke:
        record["dev_by_budget"] = {str(k):dt.score(dt.predict(net,valid,k)[0],valid[1]) for k in cfg["budgets"]}
        record.update(selected=True,dev=record["dev_by_budget"][str(cfg["selection_budget"])])
    print(arm,record,flush=True)
    return dict(**{k:cfg[k] for k in ("run_id","seed","arm","smoke","short","gate_path","params",
                    "new_params","base_params","head","deterministic","initialization","teacher")},
                updates=len(order),train_tokens=nt,layer_tokens=tokens,selection_k=cfg["selection_budget"],
                chosen=None if smoke else 1,history=[record],micro_scale=scale,total_seconds=seconds,
                peak_gib=record["peak"],device=str(device),new_param_delta={},new_param_grads={},
                cost=costs(cfg,seconds,tokens))


def initialization(source_run,seed,resource):
    return dict(run_id=source_run,arm="B0",seed=seed,chosen=resource["chosen"],sha256=resource["sha256"],
                k1_exact=True,cost=dict(seconds=resource["train_seconds"],layer_tokens=resource["layer_tokens"]))


def verify_start(net,valid,original):
    initial = dt.predict(net,valid,1)[0].cpu().numpy()
    require(np.array_equal(initial,original), "K1 initialization differs from B0")
    print("Initial K1 equals B0 elementwise",len(initial),flush=True)


def evaluate(args, out, info, net, rows, valid, init, teacher_info):
    cfg, meta = read(out/"config.json"),read(out/"train.json")
    fresh = configuration(args,net,info,2492412,init,teacher_info)
    for obj in (cfg,meta):
        report._expect(obj,initialization=init,teacher=teacher_info,smoke=False,short=False)
    report._expect(cfg,arm_spec=net.spec,hyperparameters=fresh["hyperparameters"])
    report._expect(meta,updates=STEPS,chosen=1,selection_k=net.spec["selection_budget"])
    require(len(meta["history"])==1,"Expected fixed epoch 1")
    ev = dt.evaluate(args,out,info,net,rows,valid)
    with np.load(out/"dev.npz",allow_pickle=False) as data:
        z = torch.as_tensor(data["logits"],device=valid[1].device)
    for j,k in enumerate(net.spec["budgets"]):
        require(dt.score(z[:,j].contiguous(),valid[1]) == meta["history"][0]["dev_by_budget"][str(k)],
                "Reloaded scores differ from fixed endpoint")
    ev.update(train_sha256=sha(out/"train.json"),dev_sha256=sha(out/"dev.npz"),
              initialization=init,teacher=teacher_info)
    dt.tr.save_json(out/"eval_dev.json",ev)
    return ev


def run(args):
    require(getattr(gpu_policy.select,"active",False),"Use RecurStudy/run_on_card.py")
    require(args.deterministic and 0 <= args.seed < 2**32 and 0 < args.micro_scale <= 1,
            "Expected --deterministic, valid seed and scale")
    require(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",r)
                for r in (args.run_id,args.source_run,args.cache_run)) and
            args.run_id not in {args.source_run,args.cache_run,"reference"}, "Invalid output or source")
    arm,seed = args.arm,args.seed
    out = dt.tr.run_dir(args.run_id,arm,seed)
    require(out.resolve()==out and out.exists()==args.eval,"Existing or missing output")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    random.seed(seed)
    device = dt.select_device(False)
    require(device.type=="cuda" and torch.cuda.device_count()==1,"Expected one CUDA GPU")
    gib = torch.cuda.get_device_properties(device).total_memory/2**30
    require(args.micro_scale <= (.25 if gib<20 else .5 if gib<26 else 1.),"Reduce micro-scale for all arms")
    folder,base_cfg,resource,rows,arrays,original = sweep.source(args.source_run,seed)
    info = dt.provenance(device,dt.ARMS["B0"])
    dt._check_provenance(base_cfg,info)
    info["source_sha256"].update(source_hashes(arm))
    init = initialization(args.source_run,seed,resource)
    train_rows,_,_ = dt.tr.load_chinese_splits()
    teacher_z = teacher_info = None
    if arm=="T2C":
        z,teacher_info = teacher(args.cache_run,args.source_run,seed,train_rows,base_cfg,resource)
        print("Teacher",teacher_info["metrics"],flush=True)
        teacher_z = torch.as_tensor(z,device=device)
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    valid = dt.make_batches(rows,tok,device)
    require(np.array_equal(valid[1].cpu().numpy(),arrays["gold"]), "Dev row alignment changed")
    net = backbone(lm,arm).to(device)
    if args.eval:
        return evaluate(args,out,info,net,rows,valid,init,teacher_info)
    dt.reload_model(net,folder/"best.pt")
    verify_start(net,valid,original)
    ds = dt.make_batches(train_rows,tok,device)
    require(len(ds[0])==STEPS and ds[2]==2492412 and sum(x.numel() for x,_,_ in ds[0])==2499425
            and np.array_equal(ds[1].cpu().numpy(),[r["answer"] for r in train_rows]), "Training rows changed")
    cfg = configuration(args,net,info,ds[2],init,teacher_info)
    out.mkdir(parents=True,exist_ok=False)
    dt.tr.save_json(out/"config.json",cfg)
    meta = train(net,ds,valid,teacher_z,cfg,out)
    if args.smoke:
        ks = cfg["budgets"]
        before = [dt.predict(net,valid,k)[0].cpu() for k in ks]
        del net,lm
        gc.collect()
        torch.cuda.empty_cache()
        _,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
        fresh = dt.reload_model(backbone(lm,arm).to(device),out/"best.pt")
        for k,z in zip(ks,before):
            require(torch.equal(z,dt.predict(fresh,valid,k)[0].cpu()),"Smoke reload mismatch")
        meta.update(state_dict_keys_match=True,reload_max_diff=0.,eval_budgets=ks)
    meta.update(checkpoint_sha256=sha(out/"best.pt"),config_sha256=sha(out/"config.json"))
    dt.tr.save_json(out/"train.json",meta)
    print("done",out,meta["updates"],"updates",meta["cost"],flush=True)
    return meta


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--arm",choices=list(ARMS),required=True)
    parser.add_argument("--source-run",default="decision01")
    parser.add_argument("--cache-run",default="s5cache01")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--micro-scale",type=float,default=1.)
    parser.add_argument("--deterministic",action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--eval",action="store_true")
    run(parser.parse_args())
