"""One stochastic-depth model per seed. Unlike test-time repetition, every trained exit has a loss.
A learned scalar controls blending with the frozen input. Evaluation traces are not used for training."""
from deep import *
from tail import fit as old_fit

class Loop(Deeper):
    def __init__(self,lm,n=6,r=8):
        super().__init__(lm,n,r)
        self.mix=nn.Parameter(torch.tensor(math.log(.35/.65),device='cuda'))
    def step(self,x,pe,positions):
        for block in self.layers:
            x=block(x,attention_mask=None,position_embeddings=pe,position_ids=positions,use_cache=False)
        return x
    def decode(self,h,ends):
        hidden=self.norm(h[torch.arange(len(h),device=h.device),ends])
        with torch.autocast('cuda',enabled=False):
            return hidden.float()@self.answer.T
    def forward(self,x,ends,passes=4):
        pos=torch.arange(x.shape[1],device=x.device)[None,:]
        pe=self.pos(x,position_ids=pos)
        h=x;pred=[]
        for loop in range(passes):
            if loop:h=torch.lerp(x,h,self.mix.sigmoid().to(x.dtype))
            h=self.step(h,pe,pos)
            pred.append(self.decode(h,ends))
        return torch.stack(pred,1)

@torch.no_grad()
def traces(net,part,rounds):
    net.eval()
    groups,truth,z=part
    predicted=z.new_empty(len(z),rounds,4)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for b,ends,idx in groups:
            predicted[idx]=net(b,ends,rounds)
    assert torch.isfinite(predicted).all()
    return predicted

def fit_loop(lm,ds,seed,out):
    torch.manual_seed(seed);random.seed(seed)
    looprng=random.Random(7000+seed)
    net=Loop(lm)
    pars=[p for p in net.parameters() if p.requires_grad and p is not net.mix]
    tunable=sum(p.numel() for p in pars)+1
    train,y,z=ds['train']
    dev=ds['dev']
    delta=float((traces(net,dev,1)[:,0]-dev[2]).abs().max())
    assert delta<.05
    stem=f'loop6-s{seed}'
    print(stem,tunable,'initial deviation',delta,flush=True)
    opt=torch.optim.AdamW([dict(params=pars),dict(params=[net.mix],lr=.003,weight_decay=0.)],
                            lr=.00028,weight_decay=.02,fused=True)
    total=3*len(train)
    def scale(k):
        warm=max(1,int(.06*total))
        return (k+1)/warm if k<warm else .1+.9*(.5+.5*math.cos(math.pi*(k-warm)/(total-warm)))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    history=[];best=(-1,-1000);start=time.perf_counter()
    iters={2:0,3:0,4:0}
    for epoch in range(1,4):
        net.train()
        order=list(range(len(train)));random.shuffle(order)
        for j in order:
            b,ends,ix=train[j]
            rounds=looprng.choice([2,3,4])
            iters[rounds]+=1
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=net(b,ends,rounds)
                # 50% last exit, 50% mean of all evaluated exits
                loss=.5*F.cross_entropy(logits[:,-1],y[ix])+.5*F.cross_entropy(logits.transpose(1,2),y[ix,None].expand(-1,rounds))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(pars+[net.mix],1.)
            opt.step();sch.step()
        scores=traces(net,dev,4)
        results=[objective(t,dev[1]) for t in scores.unbind(1)]
        key=sum(d['correct'] for d in results[1:]),-sum(d['loss'] for d in results[1:])
        entry=dict(epoch=epoch,by_exit=results,alpha=float(net.mix.detach().sigmoid()),seconds=round(time.perf_counter()-start,2))
        history.append(entry)
        print(stem,epoch,[z['acc'] for z in results],round(entry['alpha'],3),entry['seconds'],flush=True)
        if key>best:
            best=key;selected=epoch;artifact=adapter(net)
    torch.save(artifact,out/(stem+'.pt'))
    net.load_state_dict(artifact,strict=False)
    meta=dict(seed=seed,layers=6,rank=8,trainable=tunable,chosen=selected,schedule_hist=iters,history=history,
              alpha=float(net.mix.detach().sigmoid()),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
    (out/(stem+'.json')).write_text(json.dumps(meta,indent=2))
    for split in ['dev','test','exam','extra']:
        a=traces(net,ds[split],8)
        torch.save(a.cpu(),out/(stem+'-'+split+'.pt'))
    print('saved all 8 exit traces',stem,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--only-loop',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    out=HERE/'depth';out.mkdir(exist_ok=True)
    tok,lm=base()
    sets=data()
    ds={k:resident(lm,tok,sets[k],k,6) for k in ('dev','test','exam','extra','train')}
    for s in args.seeds:
        if not args.only_loop:fit(lm,ds,6,8,s,out)
        fit_loop(lm,ds,s,out)
