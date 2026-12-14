"""Separate low-LR continuation experiment, restricted to train and dev.
Starts with the saved epoch-3 weights, fresh AdamW; does not restore optimizer moments.
Stop after two consecutive evaluations without a >= 0.3 pp validation improvement,
or at the end of epoch 6. The original evaluation stays untouched."""
from deep import *
from all_layers import Every,ids
from policy import D,read
import corpus
def run(lm,ds,seed):
    torch.manual_seed(seed);random.seed(seed)
    net=Every(lm)
    pars=[p for p in net.parameters() if p.requires_grad]
    train,y,z=ds['train'];dev=ds['dev']
    stem=f'L28-r16-s{seed}'
    prev=read(D/(stem+'.json'))
    assert prev['chosen']==3
    restore(net,D/(stem+'.pt'))
    start_z=predict(net,dev,1)
    assert float((start_z-torch.tensor(prev['pred']['dev'],device='cuda')).abs().max())<.05
    base=objective(start_z,dev[1])
    initial=base['correct']
    print('loaded',stem,base,flush=True)
    opt=torch.optim.AdamW(pars,lr=.000028,weight_decay=.02,fused=True)
    best=initial;checkpoint=3;stale=0;history=[];t=time.monotonic()
    for ep in range(1,7):
        idx=list(range(len(train)));random.shuffle(idx)
        if ep<4:continue
        net.train()
        for j in idx:
            b,ends,ix=train[j]
            opt.zero_grad(set_to_none=True)
            size=max(1,7800//b.size(1))
            for block,stop,sel in zip(b.split(size),ends.split(size),ix.split(size)):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=F.cross_entropy(net(block,stop),y[sel],reduction='sum')/len(ix)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.)
            opt.step()
        z=predict(net,dev,1)
        r=objective(z,dev[1])
        if r['correct']-best>=math.ceil(.003*r['n']):
            best=r['correct'];checkpoint=ep;stale=0
            torch.save(adapter(net),D/f'extended-best-s{seed}.pt')
        else:stale+=1
        r.update(epoch=ep,seconds=round(time.monotonic()-t,2),stale=stale,selected=checkpoint)
        history.append(r)
        print(seed,r,flush=True)
        result=dict(seed=seed,history=prev['history']+history,selected=checkpoint,stopped=ep,
             optimizer='reset AdamW at epoch 4',continuation_lr=.000028,min_pp=.3,patience=2,cap=6)
        (D/f'extended-dev-s{seed}.json').write_text(json.dumps(result,indent=2))
        if stale>=2:break
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);args=p.parse_args()
    tok,lm=base()
    train,dev,_=corpus.load()
    sets=dict(train=train,dev=dev)
    ds={k:ids(sets,k,tok) for k in ('dev','train')}
    for s in args.seeds:run(lm,ds,s)
