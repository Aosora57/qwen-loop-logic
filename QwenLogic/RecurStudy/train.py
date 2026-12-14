from core import *
import argparse
def run(args,seed):
    method=args.method
    torch.set_num_threads(3)
    tok,lm=base()
    tr,dev=data_train()
    ds=batches(tr,tok);valid=batches(dev,tok)
    train,y,ntok=ds
    torch.manual_seed(seed);random.seed(seed)
    depths=np.random.default_rng(seed+2345)
    net=Mid(lm,method,seed)
    pars=named_trainables(net)
    n=sum(p.numel() for p in pars.values())
    path=OUT/(method+'-s'+str(seed))
    init=fixed(net,valid)
    ref=torch.tensor(get(ROOT.parent/'DepthStudy'/'depth'/f'L28-r16-s{seed}.json')['pred']['dev'],device='cuda') if method=='locked' else torch.load(ROOT.parent/'cache'/'dev.pt',map_location='cpu',weights_only=True)['z'].cuda()
    diff=float((init-ref).abs().max())
    print('init',path.name,n,diff,objective(init,valid[1]),len(train),ntok,flush=True)
    assert diff<.05
    if method=='full':assert n==596049920
    groups=[];pairs=[];optp=[]
    for back,lr in [(True,args.lr or (1e-5 if method.startswith('full') else .00028)),(False,.0001)]:
        sel=[]
        for k,p in pars.items():
            if k.startswith('base.')!=back:continue
            if p.dtype==torch.bfloat16:
                fp=nn.Parameter(p.detach().float())
                pairs.append((p,fp));sel.append(fp)
            else:sel.append(p)
        if sel:groups.append(dict(params=sel,lr=lr));optp.extend(sel)
    opt=torch.optim.AdamW(groups,weight_decay=.02,fused=True)
    total=len(train)*args.epochs
    def scale(k):
        w=max(1,int(.06*total))
        return (k+1)/w if k<w else .1+.9*(.5+.5*math.cos(math.pi*(k-w)/(total-w)))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    best=(-1,-1e9);hist=[];selected=None
    cfg=dict(method=method,seed=seed,tunable=n,initial_delta=diff,epochs=args.epochs,token_budget=args.micro,
        tokens=ntok,optimizer='fused AdamW with FP32 masters',rates=[g['initial_lr'] for g in opt.param_groups],
        steps=len(train),history=hist,gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1,args.epochs+1):
        net.train();ids=list(range(len(train)));random.shuffle(ids)
        histdepth=[0]*9
        torch.cuda.synchronize();t0=time.perf_counter();ls=0.
        for count,j in enumerate(ids):
            b,end,ix=train[j]
            t=1
            if net.has_loop:
                t=int(np.clip(depths.poisson(np.exp(depths.normal(np.log(3.)-.125,.5)))+1,1,8))
                if method in ('locked','base_lma'):t=max(2,t)
            histdepth[t]+=1
            opt.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
            cap=args.micro
            if net.has_loop:cap=min(cap, {1:7800,2:6400,3:5500,4:4600,5:4000,6:3600,7:3250,8:3000}[t])
            size=max(1,cap//b.shape[1])
            for tokens,ends,sel in zip(b.split(size),end.split(size),ix.split(size)):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=net(tokens,ends,t)
                    loss=F.cross_entropy(z,y[sel],reduction='sum')/len(ix)
                loss.backward()
                ls=ls+loss.detach()
            with torch.no_grad():
                for p,fp in pairs:
                    fp.grad=p.grad.float() if p.grad is not None else None
                    p.grad=None
            norm=torch.nn.utils.clip_grad_norm_(optp,1.)
            opt.step();sch.step()
            if pairs:
                with torch.no_grad():torch._foreach_copy_([p for p,_ in pairs],[f for _,f in pairs])
            if count in (0,39,len(train)-1):
                print(ep,count,'loss',round(float(ls)/(count+1),4),'grad',round(float(norm),4),'GB',round(torch.cuda.max_memory_allocated()/2**30,2),'sec',round(time.perf_counter()-t0,2),flush=True)
        torch.cuda.synchronize();elapsed=time.perf_counter()-t0
        k=2 if net.has_loop else 1
        score=objective(fixed(net,valid,k),valid[1])
        v=(score['correct'],-score['loss'])
        rec=dict(epoch=ep,seconds=round(elapsed,4),tok_s=int(ntok/elapsed),train_loss=float(ls)/len(train),
                 sampled=histdepth,dev_depth=k,dev=score,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))
        hist.append(rec)
        if v>best:
            best=v;selected=ep
            tmp=path.with_suffix('.temp')
            torch.save({k:p.detach().cpu().clone() for k,p in pars.items()},tmp)
            tmp.replace(path.with_suffix('.pt'))
        cfg['chosen']=selected
        put(path.with_suffix('.json'),cfg)
        print(path.name,'epoch',rec,flush=True)
    print('DONE',path.name,selected,flush=True)
def data_train():
    import corpus
    return corpus.load()[:2]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['single','full','plain','lma','locked','base_lma','full_lma'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--micro',type=int,default=7800)
    a=p.parse_args()
    run(a,a.seed)
