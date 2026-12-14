"""Execute causal per-item exits. Rows leave the GPU work batch before the next pass."""
from loop import Loop
from deep import *
import numpy as np
from policy import read,D
def prefix(model,token_ids,depth=22):
    h=model.model.embed_tokens(token_ids)
    pos=torch.arange(token_ids.shape[1],device=h.device)[None]
    pe=model.model.rotary_emb(h,position_ids=pos)
    for i in range(depth):
        h=model.model.layers[i](h,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
    return h

@torch.no_grad()
def dynamic(net,x,ends,threshold,force=None):
    # Threshold is the development-selected probability margin. Always stop by four.
    h=x
    index=torch.arange(len(x),device=x.device)
    pos=torch.arange(x.shape[1],device=x.device)[None]
    pe=net.pos(x,position_ids=pos)
    prev=None
    result=x.new_zeros((len(x),4),dtype=torch.float32)
    cost=ends.new_zeros(len(x))
    for depth in range(1,5):
        if depth>1:h=torch.lerp(x,h,net.mix.sigmoid().to(h.dtype))
        h=net.step(h,pe,pos)
        z=net.decode(h,ends)
        if depth==4:
            result[index]=z;cost[index]=depth
            break
        p=z.softmax(-1);top=p.topk(2,dim=1)
        current=z.argmax(-1)
        if prev is not None:
            gap=top.values[:,0]-top.values[:,1]
            exit_mask=(current==prev)&(gap>=threshold)
            result[index[exit_mask]]=z[exit_mask]
            cost[index[exit_mask]]=depth
            keep=torch.where(~exit_mask)[0]
            if len(keep)==0:break
            h=h[keep];x=x[keep];ends=ends[keep];index=index[keep]
            prev=current[keep]
        else:prev=current
    return result,cost

@torch.no_grad()
def run(joint=False):
    torch.set_num_threads(4)
    tok,lm=base()
    if joint:
        from joint import Joint
        net=Joint(lm);restore(net,D/'joint-s42.pt')
    else:
        net=Loop(lm);restore(net,D/'loop6-s42.pt')
    label='joint_' if joint else ''
    net.eval()
    rule=read(HERE/(label+'rules.json'))['policies']['stable_gap_screen']['threshold']
    rows=data()['test'][:256]
    seq=prepare(rows,tok)
    out={}
    for size in [1,16]:
        n=32 if size==1 else len(seq)
        ix=sorted(range(n),key=lambda i:len(seq[i][0]))
        batches=[]
        for i in range(0,n,size):
            ids=ix[i:i+size];L=max(len(seq[k][0]) for k in ids)
            b=torch.tensor([seq[k][0]+[0]*(L-len(seq[k][0])) for k in ids],device='cuda')
            ends=torch.tensor([len(seq[k][0])-1 for k in ids],device='cuda')
            batches.append((b,ends))
        modes=['single','fixed2','fixed4','dynamic']
        times={k:[] for k in modes};results={}
        def measure(mode):
            values=[];steps=[]
            torch.cuda.synchronize();start=time.perf_counter()
            for b,ends in batches:
                if not joint:x=prefix(lm,b)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if joint:x=net.pre(b) if mode=='dynamic' else b
                    if mode=='dynamic':
                        v,d=dynamic(net,x,ends,rule);steps.append(d)
                    else:v=net(x,ends,{'single':1,'fixed2':2,'fixed4':4}[mode])[:,-1]
                    values.append(v)
            torch.cuda.synchronize()
            duration=(time.perf_counter()-start)*1000/n
            return duration,torch.cat(values).cpu().argmax(-1).tolist(),torch.cat(steps).cpu().tolist() if steps else None
        for m in modes:measure(m)
        rng=random.Random(639)
        for rep in range(5):
            rng.shuffle(modes)
            for m in modes:
                elapsed,answers,steps=measure(m)
                times[m].append(round(elapsed,4));results[m]=answers
                if steps is not None:results['steps']=steps
        med={k:round(float(np.median(v)),4) for k,v in times.items()}
        out[str(size)]=dict(n=n,ids=ix,median_ms=med,runs_ms=times,outputs=results)
        print(size,n,med,'avg depth',np.mean(results['steps']),flush=True)
    (HERE/(label+'runtime.json')).write_text(json.dumps(out,indent=1))
if __name__=='__main__':run('--joint' in sys.argv)
