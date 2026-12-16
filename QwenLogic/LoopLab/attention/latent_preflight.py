"""V3 real Qwen3 acceptance checks. Run via RecurStudy/run_on_card.py on card 3 or 4."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

if __name__=="__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import loop_replay as replay, latent_token_model as latent
from attention.short_joint import ShortJoint
from rank_audit import read, require, sha, write
from common import loss

dt = replay.dt


def original_boundary(ds):
    latent.validate_batches(ds)
    return int(torch.cat([latent.starts(p)-p[:,5]-1 for _,p,_ in ds[0]]).ne(0).sum())


def mixed_train(ds):
    batches,y,_ = ds
    # Preserve an exceptional multi-piece D ending alongside an ordinary shorter example.
    candidates = [(int(end),b,j,int(i),bool(p[5]+1!=end+1-len(latent.SUFFIX)))
                  for b,(_,positions,ix) in enumerate(batches)
                  for j,(p,i) in enumerate(zip(positions.tolist(),ix.tolist()))
                  for end in [p[-1]]]
    special = min(r for r in candidates if r[-1])
    short = min(r for r in candidates if not r[-1])
    long = max(r for r in candidates if not r[-1] and r[0]<384)
    chosen = [short,special,long]
    width = max(r[0] for r in chosen)+1
    x = torch.zeros((len(chosen),width),dtype=torch.long,device=y.device)
    positions = []
    for j,(end,b,row,_,_) in enumerate(chosen):
        x[j,:end+1] = batches[b][0][row,:end+1]
        positions.append(batches[b][1][row])
    ix = [r[3] for r in chosen]
    return x,torch.stack(positions),y[ix],ix


@torch.no_grad()
def mixed_checks(lm,x,pos,seed):
    a,b,c,d = [latent.LatentModel(lm,name,seed).eval() for name in ("V3A","V3B","V3C","V3D")]
    source = dt.Decision(lm,"B0").eval()
    loop = ShortJoint(lm,"T1C").eval()
    for net in (a,b,c,d):
        net.check_tied()
    require(torch.equal(b.reasoning_tokens,d.reasoning_tokens),"Initialization differs")
    d1,d2,d4 = [latent.LatentModel(lm,name,seed) for name in ("V3D1","V3D2","V3D4")]
    require(torch.equal(d1.reasoning_tokens,lm.lm_head.weight[13].float().expand(8,-1))
            and torch.equal(d2.reasoning_tokens,d.reasoning_tokens)
            and torch.equal(d4.reasoning_tokens,d.reasoning_tokens[:1])
            and not d1.reasoning_tokens.requires_grad and not d2.reasoning_tokens.requires_grad,
            "Control mismatch")
    inp = lm.model.embed_tokens(x)
    expanded = d.embeddings(x,pos)
    p = latent.starts(pos)
    for i,start in enumerate(p.tolist()):
        expected = torch.cat([inp[i,:start],d.reasoning_tokens.to(inp),inp[i,start:]])
        require(torch.equal(expanded[i],expected),"Incorrect insertion")
    padded = x.clone()
    pad = torch.arange(x.shape[1],device=x.device)[None]>pos[:,-1:]
    require(pad.any().item(),"Expected mixed lengths")
    padded[pad] = 33
    mask = latent.causal_mask(pos,x.shape[1],8)
    steps,visits = [],[]
    def check_positions(mod,args,kwargs):
        visits.append((args[0],kwargs["position_ids"]))
    with dt.autocast_ctx(x.device):
        require(torch.equal(a(x,pos,1),source(x,pos,1)),"N=0 B0 mismatch")
        for k in (1,2,3):
            require(torch.equal(c(x,pos,k),loop(x,pos,k)),f"N=0 T1C K{k} mismatch")
        require(torch.equal(b(x,pos,1),d(x,pos,1)),"B/D K1 mismatch")
        with lm.model.layers[6].register_forward_pre_hook(check_positions,with_kwargs=True):
            z = d(x,pos,3,observer=lambda event,step,h: steps.append(h))
        require(torch.equal(z,d(padded,pos,3)),"Right padding affected scores")
        explicit = d(x,pos,3,mask=mask)
        require(torch.equal(explicit,d(padded,pos,3,mask=mask)),"Explicit padding isolation failed")
        modified = []
        other = d(x,pos,3,tokens=torch.zeros_like(d.reasoning_tokens),
                  observer=lambda event,step,h: modified.append(h))
        # A different batch shape can change floating-point reduction/SDPA kernels.
        singles = torch.cat([d(x[i:i+1,:end+1],pos[i:i+1],3) for i,end in enumerate(pos[:,-1].tolist())])
    for i,start in enumerate(p.tolist()):
        require(torch.equal(steps[-1][i,:start],modified[-1][i,:start]),"Latent leaked into prompt")
        require(mask[i,0,start,:start+1].all().item() and not mask[i,0,start,start+1:].any().item()
                and mask[i,0,pos[i,-1]+8,start:start+8].all().item(),"Mask visibility failed")
    expected_pos = torch.arange(expanded.shape[1],device=x.device)[None]
    require(len(visits)==3 and all(torch.equal(state,steps[j+1]) and torch.equal(ids,expected_pos)
            for j,(state,ids) in enumerate(visits)),"State reset or RoPE mismatch")
    require(torch.isfinite(torch.stack([z,other,singles,explicit])).all().item() and not torch.equal(z,other),
            "Nonfinite or insensitive forward")
    rows = torch.arange(len(x),device=x.device)[:,None]
    cols = p[:,None]+torch.arange(8,device=x.device)
    updates = [float((steps[i+1][rows,cols].float()-steps[i][rows,cols].float()).square().mean().sqrt())
               for i in (1,2,3)]
    require(min(updates)>0,"Latent trajectory unchanged")
    return dict(n0_b0_exact=True,n0_t1c_exact=[1,2,3],initial_pair_exact=True,controls_exact=True,
                padded_exact=True,explicit_padding_exact=True,causal_text_exact=True,rope_exact=True,
                continued_exact=True,latent_update_rms=updates,starts=p.tolist(),ends=pos[:,-1].tolist(),
                zero_logit_max_abs=float((z-other).abs().max()),mask_backend_max_abs=float((z-explicit).abs().max()),
                unbatched_max_abs=float((z-singles).abs().max()),
                unbatched_argmax_changes=int((z.argmax(1)!=singles.argmax(1)).sum()))


def update_check(lm,x,pos,y,seed):
    # Local disposable Z-only step. The separate training smoke covers full optimizer and reload.
    net = latent.LatentModel(lm,"V3D",seed).eval()
    net.base.requires_grad_(False)
    z = net.reasoning_tokens
    require(z.dtype==torch.float32 and z.is_leaf,"Expected trainable FP32 Z")
    opt = torch.optim.AdamW([z],lr=1e-5,weight_decay=.02)
    with dt.autocast_ctx(x.device):
        old = net(x,pos,3)
        value = loss(old,y).mean()
    value.backward()
    norm = z.grad.norm(dim=1)
    require(torch.isfinite(norm).all().item() and (norm>0).all().item(),"Missing Z gradients")
    opt.step()
    with torch.no_grad(),dt.autocast_ctx(x.device):
        new = net(x,pos,3)
        restored = net(x,pos,3,tokens=net.initial_tokens)
    changed = (z.bfloat16()!=net.initial_tokens.bfloat16()).sum(1)
    require((changed>0).all().item() and torch.equal(old,restored) and not torch.equal(old,new)
            and torch.isfinite(new).all().item(),"No effective BF16 token update or restore failed")
    return dict(isolated_step=True,lr=opt.param_groups[0]["lr"],grad_norm=norm.tolist(),bf16_changed=changed.tolist(),
                relative_update=float((z.detach()-net.initial_tokens).norm()/net.initial_tokens.norm()),
                logit_max_abs=float((old.detach()-new).abs().max()),restored_exact=True,
                initial_sha256=hashlib.sha256(net.initial_tokens.cpu().numpy().tobytes()).hexdigest())


@torch.no_grad()
def historical(lm,valid,index,seed,device):
    info = dt.provenance(device,dt.ARMS["B0"])
    result = {}
    for arm,run,which in (("B0","decision01","V3A"),("T1C","t101","V3C")):
        if arm=="B0":
            ids = [r["example_id"] for r in index]
            gold = np.array([r["answer"] for r in index])
            folder = dt.tr.run_dir(run,arm,seed)
            ref,_ = replay.audit.sr.reference(folder.parents[1],arm,seed,ids,gold,{})
            legacy = dt.Decision(lm,"B0")
        else:
            folder,ref,_ = replay.source(run,seed,index)
            legacy = ShortJoint(lm,arm)
        dt._check_provenance(read(folder/"config.json"),dict(info,source_sha256=ref["source_sha256"]))
        dt.reload_model(legacy,folder/"best.pt")
        net = latent.LatentModel(lm,which,seed).eval()
        net.check_tied()
        with np.load(folder/"dev.npz",allow_pickle=False) as f:
            original = f["logits"]
        budgets = net.spec["budgets"]
        for j,k in enumerate(budgets):
            z = dt.predict(net,valid,k)[0].cpu().numpy()
            require(np.array_equal(z,original[:,j]),f"{arm} K{k} historical scores changed")
            print(arm,k,len(z),"historical scores exact",flush=True)
        result[which] = dict(run_id=run,arm=arm,sha256=ref["sha256"],exact=budgets,max_abs=0.)
    return result,info


def run(run_id,seed):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",run_id),"Invalid run ID")
    out = dt.tr.run_dir(run_id,"preflight",seed)
    require(out.resolve()==out and not out.exists(),"Existing or unsafe preflight path")
    device = replay.setup(seed)
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    require(tok.encode(".",add_special_tokens=False)==[latent.PERIOD_ID],"Unexpected period token")
    rows,dev,_ = dt.tr.load_chinese_splits()
    index = dt.check_dev(dev)
    train,valid = (dt.make_batches(part,tok,device) for part in (rows,dev))
    mismatches = dict(train=original_boundary(train),dev=original_boundary(valid))
    require(mismatches==dict(train=8,dev=0),"Unexpected final-option boundary counts")
    x,pos,y,ix = mixed_train(train)
    mixed = mixed_checks(lm,x,pos,seed)
    print("mixed checks",mixed,flush=True)
    step = update_check(lm,x,pos,y,seed)
    print("isolated step",step,flush=True)
    refs,info = historical(lm,valid,index,seed,device)
    summary = dict(run_id=run_id,seed=seed,passed=True,train=len(rows),dev=len(dev),suffix=latent.SUFFIX,
                   old_endpoint_mismatches=mismatches,train_indices=ix,mixed=mixed,token_step=step,
                   historical=refs,provenance=info,peak_gib=dt.peak(device),
                   code_sha256={name:sha(HERE/name) for name in
                                ("latent_token_model.py","latent_preflight.py","short_joint.py","loop_replay.py")})
    out.mkdir(parents=True,exist_ok=False)
    write(out/"summary.json",summary)
    print("PASS",out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--seed",type=int,default=42,choices=[42])
    args = parser.parse_args()
    run(args.run_id,args.seed)
