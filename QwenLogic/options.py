"""A separate architecture: gated recurrent option comparison over seven Qwen anchor positions.
Backbone frozen. No raw answer key enters features. All trainable layers shared across passes.
"""
import torch, math, random, time, json, argparse
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
STORE=ROOT/'cache';OUT=ROOT/'results'
def read(key,device='cpu'):
    return torch.load(STORE/(key+'.pt'),map_location=device,weights_only=True)

def bias(data):
    w=torch.zeros(5,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=120,line_search_fn='strong_wolfe')
    def step():
        opt.zero_grad()
        loss=F.cross_entropy(data['z']*w[0].exp()+w[1:],data['y'])
        loss.backward()
        return loss
    opt.step(step)
    return w.detach()

def calibrate(z,w):return z*w[0].exp()+w[1:]
def metrics(z,y):
    return dict(acc=round(float(z.argmax(-1).eq(y).float().mean()),6),loss=round(F.cross_entropy(z,y).item(),6))

def standard(x):
    # x [B,5,7,1024] -> [B,7,5120]. Unit RMS per layer and token.
    x=x.float()
    return F.normalize(x,dim=-1).mul(32).transpose(1,2).flatten(2)
def train_stats(x):
    s=0;ss=0
    for b in x.split(300):
        a=standard(b)
        s=s+a.sum(0);ss=ss+a.square().sum(0)
    avg=s/len(x)
    sd=(ss/len(x)-avg.square()).clamp_min(1e-5).sqrt()
    return avg,sd
def whiten(x,avg,sd):
    return ((standard(x)-avg)/sd).clamp(-6,6)
def features(data,stats,device='cuda'):
    avg,sd,w=[r.to(device) for r in stats]
    x=torch.cat([whiten(b.to(device),avg,sd).bfloat16() for b in data['x'].split(256)])
    z=calibrate(data['z'].to(device),w)
    return x,z-z.mean(-1,keepdim=True),data['y'].to(device) if 'y' in data else None

class Independent(nn.Module):
    """Same residual topology, replacing 4-head attention with two-layer tokenwise processing."""
    def __init__(self,width):
        super().__init__()
        self.first=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Dropout(.12),
            nn.Linear(width*2,width),nn.Dropout(.12))
        self.second=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Dropout(.12),
            nn.Linear(width*2,width),nn.Dropout(.12))
    def forward(self,x):
        x=x+self.first(x)
        return x+self.second(x)

class Compare(nn.Module):
    def __init__(self,rounds,width=64):
        super().__init__()
        self.rounds=abs(rounds)
        self.proj=nn.Sequential(nn.Dropout(.25),nn.Linear(5120,width),nn.LayerNorm(width))
        self.role=nn.Parameter(torch.randn(1,7,width)*.075)
        self.logit=nn.Linear(1,width,bias=False)
        self.block=nn.TransformerEncoderLayer(width,4,width*2,.12,'gelu',batch_first=True,norm_first=True)
        if rounds<0:self.block=Independent(width)
        self.score=nn.Sequential(nn.LayerNorm(width),nn.Dropout(.1),nn.Linear(width,1))
        self.letter=nn.Linear(width,4)
        self.strength=nn.Parameter(torch.tensor(.9))
    def forward(self,x,prior):
        h=self.proj(x.float())+self.role
        q=F.pad(prior,(2,1)).unsqueeze(-1)
        anchor=h+self.logit(q)
        h=anchor
        for _ in range(self.rounds):
            h=.2*anchor+.8*self.block(h)
        scores=self.score(h[:,2:6]).squeeze(-1)
        return prior*self.strength+scores+.25*self.letter(F.layer_norm(h[:,-1],(h.shape[-1],)))

@torch.no_grad()
def evaluate(net,x,z):
    net.eval()
    return torch.cat([net(a,b) for a,b in zip(x.split(256),z.split(256))])

def train(data,dev,seed,r):
    torch.manual_seed(seed)
    x,z,y=data
    dx,dz,dy=dev
    net=Compare(r).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.06,fused=True)
    epochs=7
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*math.ceil(len(y)/128),eta_min=.00004)
    best=(-1,-1e9);history=[];name=f'compare{r}-s{seed}';t=time.time()
    for e in range(epochs):
        net.train()
        for ids in torch.randperm(len(y),device=x.device).split(128):
            pred=net(x[ids],z[ids])
            loss=F.cross_entropy(pred,y[ids],label_smoothing=.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();sched.step()
        a=evaluate(net,dx,dz)
        m=metrics(a,dy);history.append(m)
        value=m['acc'],-m['loss']
        if value>best:
            best=value;selected=e+1
            torch.save({k:v.cpu() for k,v in net.state_dict().items()},OUT/(name+'.pt'))
            torch.save(a.cpu(),OUT/(name+'-dev.pt'))
    print(name,'dev',best,'epoch',selected,'time',round(time.time()-t,2),flush=True)
    detail=dict(name=name,rounds=r,seed=seed,epochs=history,selected_epoch=selected,
                trainable=sum(p.numel() for p in net.parameters()),elapsed=round(time.time()-t,2))
    (OUT/(name+'.json')).write_text(json.dumps(detail,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',type=int,nargs='+',default=[1,3,-3])
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    tr=read('train');dv=read('dev')
    w=bias(tr)
    print('bias/temperature',w.tolist(),'dev',metrics(calibrate(dv['z'],w),dv['y']),flush=True)
    stats=(*train_stats(tr['x'].cuda()),w)
    if not (OUT/'stats.pt').exists():torch.save(tuple(v.cpu() for v in stats),OUT/'stats.pt')
    else:stats=torch.load(OUT/'stats.pt',map_location='cpu',weights_only=True)
    train_data=features(tr,stats);dev_data=features(dv,stats)
    for s in (42,43,44):
        for r in args.rounds:train(train_data,dev_data,s,r)
