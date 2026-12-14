"""Controlled LoRA span test. All layers execute once. The fourth, twelfth, etc. referred to here
are trainable spans, not recurrence counts. The frozen prefix is cached in GPU memory only."""
from pathlib import Path
import json, math, torch, random, time, argparse, copy
from torch import nn
import torch.nn.functional as F
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from extract import prepare, base, data, STORE
from tail import Rank, RecurrentTail, objective, adapter, restore, predict

class Deeper(RecurrentTail):
    def __init__(self,lm,n,r):
        nn.Module.__init__(self)
        self.layers=copy.deepcopy(lm.model.layers[-n:])
        self.pos=lm.model.rotary_emb
        self.norm=lm.model.norm
        self.register_buffer('answer',lm.lm_head.weight[32:36].detach().float().clone())
        for layer in self.layers:
            for obj,key in [(layer.self_attn,'q_proj'),(layer.self_attn,'v_proj'),(layer.self_attn,'o_proj'),(layer.mlp,'down_proj')]:
                setattr(obj,key,Rank(getattr(obj,key),r))

@torch.no_grad()
def resident(net,tok,rows,name,n):
    # Match the previous length-sorted batches. Fallback rebuilds them deterministically.
    seq=prepare(rows,tok)
    order=sorted(range(len(seq)),key=lambda k:len(seq[k][0]))
    ix=[];groups=[]
    for i in order:
        if ix and (len(ix)+1)*len(seq[i][0])>9500:groups.append(ix);ix=[]
        ix.append(i)
    if ix:groups.append(ix)
    y=torch.tensor([r['answer'] for r in rows],device='cuda')
    z=torch.empty(len(rows),4,device='cuda')
    result=[]
    for ix in groups:
        L=max(len(seq[k][0]) for k in ix)
        tokens=torch.tensor([seq[i][0]+[0]*(L-len(seq[i][0])) for i in ix],device='cuda')
        ends=torch.tensor([len(seq[i][0])-1 for i in ix],device='cuda')
        idx=torch.tensor(ix,device='cuda')
        h=net.model(input_ids=tokens,use_cache=False,output_hidden_states=True).hidden_states
        z[idx]=h[-1][torch.arange(len(ix),device='cuda'),ends].float()@net.lm_head.weight[32:36].float().T
        result.append((h[28-n].detach().clone(),ends,idx))
        del h
    print('features',name,len(rows),len(groups),flush=True)
    return result,y,z

def fit(lm,ds,n,rank,seed,out,epochs=3):
    torch.manual_seed(seed); random.seed(seed)
    net=Deeper(lm,n,rank)
    pars=[p for p in net.parameters() if p.requires_grad]
    count=sum(p.numel() for p in pars)
    train,y,z=ds['train']
    dev=ds['dev']
    check=predict(net,dev,1)
    delta=float((check-dev[2]).abs().max())
    assert delta<.05,delta
    stem=f'L{n}-r{rank}-s{seed}'
    print(stem,count,'zero-adapter max deviation',delta,flush=True)
    opt=torch.optim.AdamW(pars,lr=.00028,weight_decay=.02,fused=True)
    total=epochs*len(train)
    def scale(k):
        w=max(1,int(.06*total))
        return (k+1)/w if k<w else .1+.9*(.5+.5*math.cos(math.pi*(k-w)/(total-w)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    best=(-1,-1e9);history=[];start=time.perf_counter()
    for epoch in range(1,epochs+1):
        net.train()
        batches=list(range(len(train)));random.shuffle(batches)
        for j in batches:
            b,ends,ix=train[j]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                scores=net(b,ends,1)
                loss=F.cross_entropy(scores,y[ix])
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.)
            opt.step();sched.step()
        m=objective(predict(net,dev,1),dev[1]);m.update(epoch=epoch,seconds=round(time.perf_counter()-start,2))
        print(stem,m,flush=True);history.append(m)
        value=m['correct'],-m['loss']
        if value>best:
            best=value;chosen=epoch;artifact=adapter(net)
    torch.save(artifact,out/(stem+'.pt'))
    net.load_state_dict(artifact,strict=False)
    report=dict(layers=n,rank=rank,seed=seed,trainable=count,history=history,chosen=chosen,initial_diff=delta,
                peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2),pred={})
    for key in ('dev','test','exam','extra'):
        r=predict(net,ds[key],1).cpu()
        assert torch.isfinite(r).all()
        report['pred'][key]=r.tolist()
    (out/(stem+'.json')).write_text(json.dumps(report))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--span',type=int,default=12)
    parser.add_argument('--ranks',type=int,nargs='+',default=[4,16])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    a=parser.parse_args();torch.set_num_threads(4)
    out=HERE/'depth';out.mkdir(exist_ok=True)
    tok,lm=base()
    sets=data()
    ds={k:resident(lm,tok,sets[k],k,a.span) for k in ('dev','test','exam','extra','train')}
    for s in a.seeds:
        for r in a.ranks:fit(lm,ds,a.span,r,s,out)
if __name__=='__main__':main()
