"""Run an actual prompt-level controller on GPU. The last 14 decoder layers run once.
Plain JSON request on stdin. Optional benchmark with the model already resident."""
from evaluate import *
from halt import apply,signal,unpack
from predict import validate
def controller(kind,seed,key):
    where=OUT/f'{kind}-s{seed}-main'
    spec=get(where/'rules.json')
    rule=spec['rules'][key]
    g=torch.load(where/(key[:-1]+'.pt'),map_location='cuda',weights_only=True)
    return rule,g
@torch.no_grad()
def adaptive(net,tokens,ends,rule,g,cap=8):
    # Applied to a single prompt. Unlike thresholding dense traces, actually skips future layers.
    assert tokens.shape[0]==1
    if rule['fallback'] is not None:
        return net(tokens,ends,rule['fallback']),rule['fallback'],[]
    e,pe,pos=net.pre(tokens);h=e;memory=[[],[],[]];probs=[]
    if g['pc']:
        with torch.autocast('cuda',enabled=False):target=pool(e,ends).half().float()@g['P']*32.
    prev=None
    for t in range(1,cap+1):
        h=net.step(h,t,e,pe,pos,memory)
        with torch.autocast('cuda',enabled=False):
            state=pool(h,ends).half().float()
            if g['pc']:
                x=state@g['P']*32.
                error=(torch.cat([x,x.new_ones((1,1))],-1)@g['W']-target).square().mean(-1).sqrt()
                delta=error-prev if prev is not None else torch.zeros_like(error)
                prev=error
                tail=torch.stack([error,delta],-1)
            else:tail=state.new_zeros(1,2)
            v=torch.cat([state,tail],-1)
            p=float((((v-g['mu'])/g['std'])@g['weight']+g['bias']).sigmoid().item())
        probs.append(p)
        if t>=rule['floor'] and p<rule['cut']:break
    return net.decode(h,ends,pe,pos),t,probs

@torch.no_grad()
def bench(kind,seed):
    tok,net=setup(kind,seed)
    samples=splitdata()['test'][:32]
    seq=prepare(samples,tok)
    bs=[(torch.tensor([a[0]],device='cuda'),torch.tensor([len(a[0])-1],device='cuda')) for a in seq]
    policies={k:controller(kind,seed,k) for k in ['linear1','linear2','pc1']}
    modes=['R1','R2','R4','R8']+list(policies)
    rng=random.Random(3331)
    time_ms={k:[] for k in modes};log={}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for rep in range(4):
            order=modes.copy();rng.shuffle(order)
            for key in order:
                values=[];d=[]
                torch.cuda.synchronize();t0=time.perf_counter()
                for x,ends in bs:
                    if key in policies:
                        val,n,_=adaptive(net,x,ends,*policies[key])
                    else:n=int(key[1:]);val=net(x,ends,n)
                    values.append(val);d.append(n)
                torch.cuda.synchronize()
                ms=1000*(time.perf_counter()-t0)/len(bs)
                if rep>0:time_ms[key].append(round(ms,4))
                log[key]=dict(answers=torch.cat(values).argmax(-1).tolist(),steps=d,mean_step=float(np.mean(d)))
    for key in policies:
        answers=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for i,(b,ends) in enumerate(bs):
                r=log[key]['steps'][i]
                answers.append(int(net(b,ends,r).argmax(-1).item()))
        assert answers==log[key]['answers']
    for k in modes:log[k].update(ms=time_ms[k],median_ms=float(np.median(time_ms[k])))
    print('bench',kind,[(k,v['median_ms'],v['mean_step']) for k,v in log.items()])
    put(ROOT/f'latency-{kind}-{seed}.json',log)
@torch.no_grad()
def ask(q,kind,seed,mode):
    q=validate(q)
    tok,net=setup(kind,seed)
    ids=prepare([q],tok)[0][0]
    x=torch.tensor([ids],device='cuda');ends=torch.tensor([len(ids)-1],device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if not net.has_loop or mode.startswith('R'):
            depth=1 if not net.has_loop else int(mode[1:])
            z=net(x,ends,depth);path=[]
        else:
            z,depth,path=adaptive(net,x,ends,*controller(kind,seed,mode))
    return dict(model=kind,seed=seed,depth=depth,continue_p=path,choice='ABCD'[z.argmax(-1).item()],scores=z.softmax(-1)[0].tolist())
if __name__=='__main__':
    from contextlib import redirect_stdout
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('--method',default='lma',choices=['full','raw','prior','lma','locked','full_lma'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--mode',default='linear1',choices=['linear1','linear2','pc1','pc2']+[f'R{i+1}' for i in range(8)])
    p.add_argument('--bench',action='store_true')
    a=p.parse_args()
    if a.bench:bench(a.method,a.seed)
    else:
        with redirect_stdout(sys.stderr):out=ask(json.load(sys.stdin),a.method,a.seed,a.mode)
        print(json.dumps(out))
