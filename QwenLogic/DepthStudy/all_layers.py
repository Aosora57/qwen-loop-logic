"""All 28 blocks get rank-16 LoRA. Keep token IDs on device, not 6 GB of embedding activations."""
from deep import *

class Every(Deeper):
    def __init__(self,lm):
        super().__init__(lm,28,16)
        self.emb=lm.model.embed_tokens
    def forward(self,x,ends,passes=1,alpha=.35):
        return super().forward(self.emb(x),ends,passes,alpha)

def ids(sets,k,tok):
    seq=prepare(sets[k],tok)
    ids=torch.tensor([r['answer'] for r in sets[k]],device='cuda')
    groups=[]
    ix=[]
    for i in sorted(range(len(seq)),key=lambda j:len(seq[j][0])):
        if ix and (len(ix)+1)*len(seq[i][0])>9500:groups.append(ix); ix=[]
        ix.append(i)
    groups.append(ix)
    result=[]
    for batch in groups:
        L=max(len(seq[j][0]) for j in batch)
        x=torch.tensor([seq[j][0]+[0]*(L-len(seq[j][0])) for j in batch],device='cuda')
        ends=torch.tensor([len(seq[j][0])-1 for j in batch],device='cuda')
        result.append((x,ends,torch.tensor(batch,device='cuda')))
    z=torch.load(STORE/(k+'.pt'),weights_only=True,map_location='cpu')['z'].cuda()
    return result,ids,z

def run(lm,ds,seed,out):
    torch.manual_seed(seed);random.seed(seed)
    net=Every(lm)
    pars=[p for p in net.parameters() if p.requires_grad]
    count=sum(p.numel() for p in pars)
    train,y,z=ds['train'];dev=ds['dev']
    delta=float((predict(net,dev,1)-dev[2]).abs().max())
    assert delta<.05,delta
    stem=f'L28-r16-s{seed}'
    print(stem,count,'zero-adapter deviation',delta,flush=True)
    opt=torch.optim.AdamW(pars,lr=.00028,weight_decay=.02,fused=True)
    total=len(train)*3
    def scale(k):
        w=max(1,int(.06*total))
        return (k+1)/w if k<w else .1+.9*(.5+.5*math.cos(math.pi*(k-w)/(total-w)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    best=(-1,-1e9);history=[];t=time.monotonic()
    for epoch in range(1,4):
        net.train(); idx=list(range(len(train)));random.shuffle(idx)
        for j in idx:
            b,ends,ix=train[j]
            opt.zero_grad(set_to_none=True)
            # Split only if the memory budget is tight, retaining an identical effective minibatch.
            size=max(1,7800//b.size(1))
            for block,stop,sel in zip(b.split(size),ends.split(size),ix.split(size)):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    scores=net(block,stop)
                    loss=F.cross_entropy(scores,y[sel],reduction='sum')/len(ix)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.)
            opt.step();sched.step()
        m=objective(predict(net,dev,1),dev[1]);m.update(epoch=epoch,seconds=round(time.monotonic()-t,2))
        print(stem,m,flush=True);history.append(m)
        val=m['correct'],-m['loss']
        if val>best:best=val;chosen=epoch;artifact=adapter(net)
    torch.save(artifact,out/(stem+'.pt'))
    net.load_state_dict(artifact,strict=False)
    report=dict(layers=28,rank=16,seed=seed,trainable=count,history=history,chosen=chosen,initial_diff=delta,
        peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2),pred={})
    for k in ('dev','test','exam','extra'):
        z=predict(net,ds[k],1)
        assert torch.isfinite(z).all()
        report['pred'][k]=z.cpu().tolist()
    (out/(stem+'.json')).write_text(json.dumps(report))
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);args=p.parse_args()
    out=HERE/'depth';out.mkdir(exist_ok=True)
    tok,lm=base()
    sets=data()
    ds={k:ids(sets,k,tok) for k in ('dev','test','exam','extra','train')}
    for s in args.seeds:run(lm,ds,s,out)
