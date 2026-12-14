"""Matched greedy ABCD readout. Decode every counterfactual exit offline. No halting label is needed at test time."""
from core import *
import argparse, gc, corpus
def splitdata():
    train,dev,test=corpus.load()
    rng=random.Random(793)
    groups={k:get(ROOT.parent/'data'/v) for k,v in [('exam','external.json'),('extra','extra.json')]}
    groups.update(dev=dev,test=test,ceval=get(ROOT/'external'/'ceval.json'),mtr=get(ROOT/'external'/'mtr.json'),
                  gatefit=rng.sample(train,2048))
    return groups
def pool(h,ends):
    keep=torch.arange(h.shape[1],device=h.device)[None,:]<=ends[:,None]
    return F.normalize((h.float()*keep.unsqueeze(-1)).sum(1)/(ends+1)[:,None],dim=-1)
def setup(kind,seed):
    select_gpu()
    if kind=='base':
        from transformers import AutoTokenizer,AutoModelForCausalLM
        tok=AutoTokenizer.from_pretrained(ROOT/'base_model',local_files_only=True)
        lm=AutoModelForCausalLM.from_pretrained(ROOT/'base_model',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
        assert sum(p.numel() for p in lm.parameters())==596049920
        assert [tok.encode(c,add_special_tokens=False) for c in 'ABCD']==[[32],[33],[34],[35]]
        class Direct:
            def apply_chat_template(self,*args,**kw):return '[REPLACE]\n答案：'
            def __call__(self,*args,**kw):return tok(*args,**kw)
        return Direct(),Mid(lm,'raw').eval()
    tok,lm=base()
    if kind=='prior':
        net=Mid(lm,'single');net.load_single(seed)
    else:
        net=Mid(lm,kind,seed)
        if kind!='raw':
            path=OUT/f'{kind}-s{seed}.pt'
            load_net(net,path)
    return tok,net.requires_grad_(False).eval()
@torch.no_grad()
def record(net,ds,steps,read=True,window=3,features=True):
    groups,y,_=ds
    z=torch.empty((len(y),steps,4),device='cuda')
    if features:
        hidden=torch.empty((len(y),steps,1024),device='cuda',dtype=torch.float16)
        evidence=torch.empty((len(y),1024),device='cuda',dtype=torch.float16)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for b,ends,ix in groups:
            e,pe,pos=net.pre(b);h=e;mem=[[],[],[]]
            if features:evidence[ix]=pool(e,ends).half()
            for j in range(steps):
                h=net.step(h,j+1,e,pe,pos,mem,read,window)
                z[ix,j]=net.decode(h,ends,pe,pos)
                if features:hidden[ix,j]=pool(h,ends).half()
    assert torch.isfinite(z).all()
    d=dict(logits=z.cpu().numpy())
    if features:d.update(state=hidden.cpu().numpy(),evidence=evidence.cpu().numpy())
    return d
def run(kind,seed,parts,steps=8,mode='main'):
    torch.set_num_threads(3)
    t0=time.perf_counter()
    tok,net=setup(kind,seed)
    n=steps if net.has_loop else 1
    if mode!='main':assert net.has_memory
    path=OUT/f'{kind}-s{seed}-{mode}'
    path.mkdir(exist_ok=True)
    logs={}
    for k,rows in parts.items():
        features=net.has_memory and mode=='main'
        if k=='gatefit' and not features:continue
        ds=batches(rows,tok)
        d=record(net,ds,n,mode!='off',1 if mode=='recent' else 3,features)
        z=d['logits']
        if k in ('dev','exam','extra','test') and kind in ('locked','prior','raw'):
            reference=get(ROOT.parent/'DepthStudy'/'depth'/f'L28-r16-s{seed}.json')['pred'][k] if kind!='raw' else get(ROOT.parent/'results'/f'choices-{k}.json')['views']['0123']['raw']
            gap=float(abs(z[:,0]-np.array(reference)).max())
            assert gap<.05,(kind,k,gap)
        if k=='dev' and kind not in ('raw','prior','base') and mode=='main':
            meta=get(OUT/f'{kind}-s{seed}.json')
            r=meta['history'][meta['chosen']-1]
            assert int((z[:,r['dev_depth']-1].argmax(-1)==ds[1].cpu().numpy()).sum())==r['dev']['correct']
        obs=dict(ids=np.array([str(r['example_id']) for r in rows]),gold=ds[1].cpu().numpy(),**d)
        np.savez(path/(k+'.npz'),**obs)
        logs[k]=dict(n=len(rows),counts=(z.argmax(-1)==obs['gold'][:,None]).sum(0).tolist())
        print(kind,mode,k,logs[k],round(time.perf_counter()-t0,1),flush=True)
    put(path/'counts.json',logs)
    del net,tok
    gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kinds',nargs='+')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=8)
    p.add_argument('--mode',choices=['main','off','recent'],default='main')
    a=p.parse_args()
    for kind in a.kinds:run(kind,a.seed,splitdata(),a.steps,a.mode)
    print('DONE evaluate')
