"""Compare full and LoRA inference on identical input IDs. Do not write a merged model to disk."""
from evaluate import *
def merge(net):
    from tail import Rank
    for block in net.base.model.layers:
        for obj,key in [(block.self_attn,'q_proj'),(block.self_attn,'v_proj'),(block.self_attn,'o_proj'),(block.mlp,'down_proj')]:
            m=getattr(obj,key)
            assert isinstance(m,Rank)
            merged=m.base.weight.float()+2.*(m.b.weight.float()@m.a.weight.float())
            m.base.weight.copy_(merged)
            setattr(obj,key,m.base)
@torch.no_grad()
def measure():
    torch.set_num_threads(3)
    tok,prior=setup('prior',42)
    _,full=setup('full',42)
    _,merged=setup('prior',42);merge(merged)
    nets={'LoRA':prior,'merged':merged,'full':full}
    rows=splitdata()['test'][:128]
    seq=prepare(rows,tok)
    results={}
    for bs,n in [(1,32),(16,128)]:
        values={k:[] for k in nets}
        out={}
        groups=[];order=sorted(range(n),key=lambda i:len(seq[i][0]))
        for j in range(0,n,bs):
            ix=order[j:j+bs];L=max(len(seq[i][0]) for i in ix)
            b=torch.tensor([seq[i][0]+[0]*(L-len(seq[i][0])) for i in ix],device='cuda')
            ends=torch.tensor([len(seq[i][0])-1 for i in ix],device='cuda')
            groups.append((b,ends))
        rng=random.Random(300)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for repeat in range(6):
                names=list(nets);rng.shuffle(names)
                for kind in names:
                    torch.cuda.synchronize();t0=time.perf_counter()
                    z=[nets[kind](x,end,1) for x,end in groups]
                    torch.cuda.synchronize()
                    dt=1000*(time.perf_counter()-t0)/n
                    if repeat:values[kind].append(round(dt,4))
                    out[kind]=torch.cat(z).argmax(-1).tolist()
        med={k:round(float(np.median(z)),4) for k,z in values.items()}
        flips=int((np.array(out['LoRA'])!=np.array(out['merged'])).sum())
        results[str(bs)]=dict(n=n,order=order,ms=values,median=med,pred=out,merge_changes=flips)
        print('speed',bs,n,med,flips)
    put(ROOT/'inference_cost.json',results)
if __name__=='__main__':measure()
