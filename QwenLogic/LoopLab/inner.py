"""Middle-block Euler recurrence. One sampled endpoint budget per batch."""
from common import *

class Damped(Mid):
    def __init__(self,lm):
        super().__init__(lm,'full')
    def prefix(self,x):
        h=self.base.model.embed_tokens(x)
        pos=torch.arange(x.size(1),device=x.device)[None]
        pe=self.base.model.rotary_emb(h,position_ids=pos)
        return self.segment(h,0,9,pe,pos),pe,pos
    def run_budget(self,u,pe,pos,ends,k,damp=True):
        h=u
        for j in range(k):
            q=self.segment(h,9,19,pe,pos)
            if k==1 or not damp:h=q
            else:h=torch.lerp(h.float(),q.float(),1./k).to(q.dtype)
        h=self.segment(h,19,28,pe,pos)
        h=self.base.model.norm(h[torch.arange(len(h),device=h.device),ends])
        with torch.autocast('cuda',enabled=False):
            return h.float()@self.base.lm_head.weight[32:36].float().T
    def forward(self,x,ends,k=1,damp=True):
        return self.run_budget(*self.prefix(x),ends,k,damp)

@torch.no_grad()
def predict(net,ds,depths,damp=True):
    bs,y,_=ds
    z=torch.empty((len(y),len(depths),4),device=y.device)
    net.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x,end,ix in bs:
            pre=net.prefix(x)
            for j,k in enumerate(depths):
                z[ix,j]=net.run_budget(*pre,end,k,damp)
    return z

def train(kind,seed):
    init(seed)
    assert kind in ('one','damp')
    tok,lm=base()
    tr,dv,*_=corpus.load()
    bs,y,nt=batches(tr,tok)
    valid=batches(dv,tok)
    net=Damped(lm)
    torch.manual_seed(seed)
    rng=random.Random(seed)
    budget_rng=random.Random(2026+seed)
    test=predict(net,valid,[1])[:,0]
    ref=torch.load(HERE.parent/'cache/dev.pt',map_location='cpu',weights_only=True)['z'].cuda()
    gap=float((test-ref).abs().max())
    assert gap<.05
    depth=1 if kind=='one' else 4
    name=kind+'-'+str(seed)
    p=[v for v in net.parameters() if v.requires_grad]
    n=sum(v.numel() for v in p)
    assert n==596049920
    master=[nn.Parameter(v.detach().float().clone()) for v in p]
    opt=torch.optim.AdamW(master,lr=1e-5,weight_decay=.02,fused=True)
    total=len(bs)*3
    w=max(1,int(.06*total))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/w if i<w else .1+.9*.5*(1+math.cos(math.pi*(i-w)/(total-w))))
    best=(-1,-1e9)
    cfg=dict(method=kind,seed=seed,updates=total,params=n,max_initial_diff=gap,train_tokens=nt,dev_depth=depth,history=[])
    print('start',name,n,len(bs),gap,score(test,valid[1]),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for ep in (1,2,3):
        net.train()
        ids=list(range(len(bs)));rng.shuffle(ids)
        hist=[0]*5
        num=0; layercost=0
        torch.cuda.synchronize()
        t=time.perf_counter()
        for j,b in enumerate(ids):
            x,end,ix=bs[b]
            budget=budget_rng.randint(1,4)
            k=budget if kind=='damp' else 1
            hist[k]+=1
            layercost+=int(x.numel())*(28+10*(k-1))
            # Both arms use the same microbatch partitions to avoid order/numerics confounds.
            size=max(1,[0,7600,5400,4200,3500][budget]//x.shape[1])
            opt.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
            for start in range(0,len(ix),size):
                sel=slice(start,start+size)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=net(x[sel],end[sel],k)
                    val=loss(z,y[ix[sel]]).sum()/len(ix)
                val.backward()
                num=num+val.detach()*len(ix)
            with torch.no_grad():
                for v,f in zip(p,master):
                    f.grad=v.grad.float()
                    v.grad=None
            grad=torch.nn.utils.clip_grad_norm_(master,1.)
            opt.step();sch.step()
            with torch.no_grad():torch._foreach_copy_(p,master)
            if j in (0,9,len(bs)-1) or j%80==79:
                print(ep,j,k,'loss',round(float(num)/sum(len(bs[idx][0]) for idx in ids[:j+1]),4),'grad',round(float(grad),3),
                    'mem',round(torch.cuda.max_memory_allocated()/2**30,2),'sec',round(time.perf_counter()-t,1),flush=True)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-t
        met=score(predict(net,valid,[depth])[:,0],valid[1])
        q=(met['correct'],-met['nll'])
        if q>best:
            best=q;cfg['chosen']=ep;save_net(net,OUT/(name+'.pt'))
        record=dict(epoch=ep,depth_hist=hist,layer_tokens=layercost,loss=float(num)/len(y),dev=met,
                    seconds=round(seconds,3),peak=round(torch.cuda.max_memory_allocated()/2**30,3))
        cfg['history'].append(record)
        save(OUT/(name+'.json'),cfg)
        print('epoch',record,flush=True)
    print('DONE',name,cfg['chosen'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind',choices=['one','damp']);a.add_argument('seeds',nargs='+',type=int)
    opt=a.parse_args()
    for s in opt.seeds:
        train(opt.kind,s)
        torch.cuda.empty_cache()
