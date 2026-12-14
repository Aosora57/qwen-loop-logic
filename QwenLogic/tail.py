"""Qwen3: replay decoder blocks 26-28 from a lossless cache of block-25 outputs.
Low rank updates to Q,V,O and MLP down are the SAME size in the one- and two-pass arms.
"""
import os, json, random, time, math, copy, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from extract import ROOT,STORE,base
OUT=ROOT/'results'

class Rank(nn.Module):
    def __init__(self,base,r):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,r,bias=False,device='cuda')
        self.b=nn.Linear(r,base.out_features,bias=False,device='cuda')
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        delta=self.b(self.a(x))
        return self.base(x)+delta*2.

class RecurrentTail(nn.Module):
    def __init__(self,lm,r=16):
        super().__init__()
        # Copy the structure so each experiment starts from identical untouched Qwen weights.
        self.layers=copy.deepcopy(lm.model.layers[25:28])
        self.pos=lm.model.rotary_emb
        self.norm=lm.model.norm
        self.register_buffer('answer',lm.lm_head.weight[32:36].detach().float().clone())
        for layer in self.layers:
            for group,key in [(layer.self_attn,'q_proj'),(layer.self_attn,'v_proj'),(layer.self_attn,'o_proj'),(layer.mlp,'down_proj')]:
                setattr(group,key,Rank(getattr(group,key),r))
    def forward(self,x,ends,passes=1,alpha=.35):
        pos=torch.arange(x.shape[1],device=x.device)[None,:]
        pe=self.pos(x,position_ids=pos)
        y=x
        for loop in range(passes):
            if loop:
                y=torch.lerp(x,y,alpha)
            for block in self.layers:
                y=block(y,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
        last=self.norm(y[torch.arange(len(y),device=x.device),ends])
        with torch.autocast('cuda',enabled=False):
            return last.float()@self.answer.T

def corpus_state(name,where='cpu'):
    index=json.loads((STORE/(name+'-states')/'index.json').read_text())
    meta=torch.load(STORE/(name+'.pt'),map_location='cpu',weights_only=True)
    batches=[]
    for j,rec in enumerate(index):
        ix=rec['ix'];lens=rec['lengths']
        path=STORE/(name+'-states')/f'{j:04d}.pt'
        h=torch.load(path,map_location='cpu',weights_only=True)
        b=nn.utils.rnn.pad_sequence(h.split(lens),batch_first=True).to(where)
        batches.append((b,torch.tensor(lens,device='cuda')-1,torch.tensor(ix,device='cuda')))
    return batches,meta['y'].cuda(),meta['z'].cuda()

@torch.no_grad()
def predict(net,data,d,alpha=.35):
    net.eval()
    groups,truth,z=data
    pred=torch.empty_like(z)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for b,ends,i in groups:
            pred[i]=net(b.cuda(),ends,d,alpha)
    return pred

def objective(z,y):
    return dict(n=len(y),correct=int(z.argmax(-1).eq(y).sum()),acc=round(float(z.argmax(-1).eq(y).float().mean()),6),
                loss=round(F.cross_entropy(z,y).item(),6))
def adapter(net):
    return {k:p.detach().cpu().clone() for k,p in net.named_parameters() if p.requires_grad}
def restore(net,path):
    weights=torch.load(path,weights_only=True,map_location='cpu')
    assert set(weights)==set(adapter(net))
    net.load_state_dict(weights,strict=False)
def fit(lm,data,dev,seed,passes,args):
    torch.manual_seed(seed);random.seed(seed)
    net=RecurrentTail(lm,args.rank)
    pars=[p for p in net.parameters() if p.requires_grad]
    trainable=sum(p.numel() for p in pars)
    groups,y,z=data
    name=f'tail{passes}-s{seed}'
    print(name,'tunable',trainable,flush=True)
    check=predict(net,dev,1)
    delta=(check-dev[2]).abs().max().item()
    assert delta<.05,(delta,objective(check,dev[1]))
    raw=objective(predict(net,dev,passes,args.alpha),dev[1])
    print('pre-adaptation',raw,'delta',delta,flush=True)
    opt=torch.optim.AdamW(pars,lr=args.lr,weight_decay=.02,fused=True)
    total=len(groups)*args.epochs
    def scale(k):
        w=max(1,int(.06*total))
        return (k+1)/w if k<w else .1+.9*(.5+.5*math.cos(math.pi*(k-w)/(total-w)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    best=(-1,-1e9);history=[];start=time.monotonic()
    for epoch in range(1,args.epochs+1):
        net.train()
        indices=list(range(len(groups)));random.shuffle(indices)
        for step,j in enumerate(indices):
            b,ends,ix=groups[j]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(b.cuda(),ends,passes,args.alpha)
                loss=F.cross_entropy(pred,y[ix])
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.)
            opt.step();scheduler.step()
        scores=predict(net,dev,passes,args.alpha)
        m=objective(scores,dev[1]);m['epoch']=epoch;m['elapsed']=round(time.monotonic()-start,2)
        print(name,m,flush=True)
        history.append(m)
        score=m['correct'],-m['loss']
        if score>best:
            best=score;selected=epoch
            torch.save(adapter(net),OUT/(name+'.pt'))
            torch.save(scores.cpu(),OUT/(name+'-dev.pt'))
    log=dict(model=name,seed=seed,passes=passes,rank=args.rank,alpha=args.alpha,lr=args.lr,trainable=trainable,
             selected_epoch=selected,pretrain=raw,dev=history,base_max_diff=delta,peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2))
    (OUT/(name+'.json')).write_text(json.dumps(log,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--passes',type=int,nargs='+',default=[1,2])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr',type=float,default=.00028)
    p.add_argument('--alpha',type=float,default=.35)
    p.add_argument('--rank',type=int,default=16)
    a=p.parse_args()
    torch.set_num_threads(4)
    _,lm=base()
    train=corpus_state('train','cuda' if torch.cuda.mem_get_info()[0]>(16<<30) else 'cpu')
    dev=corpus_state('dev','cuda')
    for s in a.seeds:
        for d in a.passes:fit(lm,train,dev,s,d,a)
