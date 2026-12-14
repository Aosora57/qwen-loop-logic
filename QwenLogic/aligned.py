"""Follow-up study after primary results. Four cyclic views per question for both training and test.
Alignment and pooling happen before a permutation-equivariant head; one question has ONE loss.
"""
import argparse,time,json,math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from options import OUT,read,features,evaluate,metrics
from score import weights,ROT,SEEDS,save

def merge(pieces,stats,device):
    total=None;logit=None;labels=None
    for view in pieces:
        x,z,y=features(view,stats,device)
        order=torch.tensor(view['order'],device=device)
        idx=order.argsort()
        # Whiten at original token position, then realign to the text identity of each choice.
        aligned=x.float()
        aligned[:,2:6]=x.index_select(1,idx+2).float()
        if total is None:
            total=aligned;logit=z[:,idx];labels=order[y] if y is not None else None
        else:
            total.add_(aligned)
            logit.add_(z[:,idx])
            if y is not None:assert torch.equal(order[y],labels)
    return (total*.25).bfloat16(),logit*.25,labels

class Aligned(nn.Module):
    def __init__(self,r,width=64):
        super().__init__()
        self.rounds=r
        self.proj=nn.Sequential(nn.Dropout(.25),nn.Linear(5120,width),nn.LayerNorm(width))
        self.role=nn.Parameter(torch.randn(1,4,width)*.075)
        self.logit=nn.Linear(1,width,bias=False)
        self.block=nn.TransformerEncoderLayer(width,4,width*2,.12,'gelu',batch_first=True,norm_first=True)
        self.score=nn.Sequential(nn.LayerNorm(width),nn.Dropout(.1),nn.Linear(width,1))
        self.strength=nn.Parameter(torch.tensor(.9))
    def forward(self,x,z):
        role=torch.cat((self.role[:,:2],self.role[:,2:3].expand(-1,4,-1),self.role[:,3:]),1)
        h=self.proj(x.float())+role+self.logit(F.pad(z,(2,1)).unsqueeze(-1))
        anchor=h
        for _ in range(self.rounds):h=.2*anchor+.8*self.block(h)
        return self.score(h[:,2:6]).squeeze(-1)+self.strength*z
def dataset(part,device='cuda'):
    return merge((read(part+o) for o in ROT),weights('stats'),device)
def train(tr,dv,r,seed):
    torch.manual_seed(seed)
    x,z,y=tr;vx,vz,vy=dv
    net=Aligned(r).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.06,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,7*math.ceil(len(y)/128),eta_min=.00004)
    best=(-1,-1e9);history=[];t=time.time()
    name=f'aligned{r}-s{seed}'
    for epoch in range(1,8):
        net.train()
        for ix in torch.randperm(len(y),device=x.device).split(128):
            f=net(x[ix],z[ix])
            loss=F.cross_entropy(f,y[ix],label_smoothing=.04)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();sched.step()
        score=metrics(evaluate(net,vx,vz),vy);history.append(score)
        value=score['acc'],-score['loss']
        if value>best:
            best=value;sel=epoch
            torch.save({k:v.cpu() for k,v in net.state_dict().items()},OUT/(name+'.pt'))
    print(name,best,sel,flush=True)
    save(name,dict(rounds=r,seed=seed,epoch=sel,dev=history,parameters=sum(p.numel() for p in net.parameters()),seconds=round(time.time()-t,3)))

if __name__=='__main__':
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    p=argparse.ArgumentParser();p.add_argument('--eval-only',action='store_true');args=p.parse_args()
    if not args.eval_only:
        tr=dataset('train');dv=dataset('dev')
        for s in SEEDS:
            for r in (1,3):train(tr,dv,r,s)
        del tr,dv
    for split in ('dev','test','exam','extra'):
        x,z,y=dataset(split)
        result=dict(gold=y.tolist(),raw_calibrated=z.tolist())
        for s in SEEDS:
            for r in (1,3):
                name=f'aligned{r}-s{s}'
                net=Aligned(r).cuda()
                net.load_state_dict(weights(name))
                result[name]=evaluate(net,x,z).tolist()
        save('alignedpred-'+split,result)
        print('saved',split,flush=True)
