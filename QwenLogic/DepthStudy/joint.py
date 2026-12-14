"""Joint study. Same all-layer rank and data, with the last 3 blocks tied across time.
Each seed starts from vanilla Qwen. There is one extra scalar vs all_layers.py."""
from deep import *
from all_layers import Every,ids
from policy import D

class Joint(Every):
    def __init__(self,lm):
        super().__init__(lm)
        self.mix=nn.Parameter(torch.tensor(math.log(.35/.65),device='cuda'))
    def pre(self,tokens):
        h=self.emb(tokens)
        pos=torch.arange(h.shape[1],device=h.device)[None,:]
        pe=self.pos(h,position_ids=pos)
        for idx in range(25):
            h=self.layers[idx](h,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
        return h
    def step(self,x,pe,positions):
        for idx in range(25,28):
            x=self.layers[idx](x,attention_mask=None,position_embeddings=pe,position_ids=positions,use_cache=False)
        return x
    def decode(self,h,ends):
        x=self.norm(h[torch.arange(len(h),device=h.device),ends])
        with torch.autocast('cuda',enabled=False):
            return x.float()@self.answer.T
    def forward(self,tokens,ends,passes=4):
        x=self.pre(tokens)
        pos=torch.arange(x.shape[1],device=x.device)[None,:]
        pe=self.pos(x,position_ids=pos)
        h=x;logits=[]
        for k in range(passes):
            if k:h=torch.lerp(x,h,self.mix.sigmoid().to(x.dtype))
            h=self.step(h,pe,pos)
            logits.append(self.decode(h,ends))
        return torch.stack(logits,1)

@torch.no_grad()
def evaluate(net,part,passes):
    net.eval()
    batches,y,z=part
    output=z.new_empty((len(y),passes,4))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for b,ends,ix in batches:
            output[ix]=net(b,ends,passes)
    assert torch.isfinite(output).all()
    return output

def run(lm,ds,seed):
    torch.manual_seed(seed);random.seed(seed)
    gen=random.Random(7000+seed)
    net=Joint(lm)
    pars=[p for p in net.parameters() if p.requires_grad and p is not net.mix]
    count=sum(p.numel() for p in pars)+1
    train,y,z=ds['train'];dev=ds['dev']
    delta=float((evaluate(net,dev,1)[:,0]-dev[2]).abs().max())
    assert delta<.05,delta
    stem=f'joint-s{seed}'
    print(stem,count,'zero-adapter deviation',delta,flush=True)
    opt=torch.optim.AdamW([dict(params=pars),dict(params=[net.mix],lr=.003,weight_decay=0.)],lr=.00028,weight_decay=.02,fused=True)
    total=len(train)*3
    def scale(k):
        w=max(1,int(.06*total))
        return (k+1)/w if k<w else .1+.9*(.5+.5*math.cos(math.pi*(k-w)/(total-w)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    best=(-1,-1e9);history=[];t=time.monotonic();n={2:0,3:0,4:0}
    for epoch in range(1,4):
        net.train();idx=list(range(len(train)));random.shuffle(idx)
        for j in idx:
            b,ends,ix=train[j]
            opt.zero_grad(set_to_none=True)
            rounds=gen.choice([2,3,4]);n[rounds]+=1
            size=max(1,7800//b.size(1))
            for block,stop,sel in zip(b.split(size),ends.split(size),ix.split(size)):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    scores=net(block,stop,rounds)
                    loss=.5*F.cross_entropy(scores[:,-1],y[sel])+.5*F.cross_entropy(scores.transpose(1,2),y[sel,None].expand(-1,rounds))
                    loss=loss*len(sel)/len(ix)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(pars+[net.mix],1.)
            opt.step();sched.step()
        val=evaluate(net,dev,4)
        results=[objective(t1,dev[1]) for t1 in val.unbind(1)]
        score=sum(d['correct'] for d in results[1:]),-sum(d['loss'] for d in results[1:])
        entry=dict(epoch=epoch,by_exit=results,alpha=float(net.mix.detach().sigmoid()),seconds=round(time.monotonic()-t,2))
        history.append(entry)
        print(stem,epoch,[r['acc'] for r in results],round(entry['alpha'],3),entry['seconds'],flush=True)
        if score>best:best=score;chosen=epoch;artifact=adapter(net)
    torch.save(artifact,D/(stem+'.pt'))
    net.load_state_dict(artifact,strict=False)
    report=dict(layers=28,repeat=3,rank=16,seed=seed,trainable=count,history=history,chosen=chosen,initial_diff=delta,
        schedule_hist=n,alpha=float(net.mix.detach().sigmoid()),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
    for k in ('dev','test','exam','extra'):
        torch.save(evaluate(net,ds[k],8).cpu(),D/(stem+'-'+k+'.pt'))
    (D/(stem+'.json')).write_text(json.dumps(report,indent=2))
    print(stem,'saved',flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);args=p.parse_args()
    D.mkdir(exist_ok=True)
    tok,lm=base()
    sets=data()
    ds={k:ids(sets,k,tok) for k in ('dev','test','exam','extra','train')}
    for s in args.seeds:run(lm,ds,s)
