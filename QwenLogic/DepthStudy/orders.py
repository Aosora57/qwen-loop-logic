"""Secondary: challenge all-layer rank-16 LoRA with cyclic option reordering.
Same four views as the previous original and aligned controls. No additional tuning."""
from all_layers import Every
from deep import *
from policy import D,read,put,truth,keys,paired,percent,SEEDS
import numpy as np
@torch.no_grad()
def evaluate(model,seq):
    order=sorted(range(len(seq)),key=lambda k:len(seq[k][0]))
    batches=[];row=[]
    for i in order:
        if row and (len(row)+1)*len(seq[i][0])>9500:batches.append(row);row=[]
        row.append(i)
    if row:batches.append(row)
    z=torch.empty(len(seq),4,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for ix in batches:
            L=max(len(seq[k][0]) for k in ix)
            ids=torch.tensor([seq[k][0]+[0]*(L-len(seq[k][0])) for k in ix],device='cuda')
            ends=torch.tensor([len(seq[k][0])-1 for k in ix],device='cuda')
            z[torch.tensor(ix,device='cuda')]=model(ids,ends)
    return z.cpu().numpy()
def rotate(seeds):
    torch.set_num_threads(4)
    tok,lm=base()
    net=Every(lm).eval()
    sets=data()
    for k in ('exam','extra','test'):
        orders=((1,2,3,0),(2,3,0,1),(3,0,1,2))
        inputs=[prepare(sets[k],tok,o) for o in orders]
        for s in seeds:
            restore(net,D/f'L28-r16-s{s}.pt')
            result=[read(D/f'L28-r16-s{s}.json')['pred'][k]]
            for x,o in zip(inputs,orders):
                result.append(evaluate(net,x)[:,np.argsort(o)].tolist())
            (D/f'orders-{k}-s{s}.json').write_text(json.dumps(result))
            print(k,s,'rotation records saved',flush=True)
def summarize():
    sets=data()
    out={}
    data1={k:np.array([read(D/f'orders-{k}-s{s}.json') for s in SEEDS]) for k in ('exam','extra','test')}
    data1['national']=np.concatenate([data1['exam'],data1['extra']],axis=2)
    sets['national']=sets['exam']+sets['extra']
    for k,arr in data1.items():
        y=truth(sets[k])
        pooled=arr.mean(1).argmax(-1)==y;once=arr[:,0].argmax(-1)==y
        result=dict(one=percent(once),four=percent(pooled),correct=pooled.sum(1).tolist(),
            content_consistent=percent((arr.argmax(-1)==arr[:,0:1].argmax(-1)).all(1)),
            four_vs_one=paired(pooled.mean(0)-once.mean(0),keys(sets[k])))
        print(k,result,flush=True);out[k]=result
    put('order_summary.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='*',default=SEEDS);p.add_argument('--summary',action='store_true')
    a=p.parse_args()
    if a.seeds:rotate(a.seeds)
    if a.summary:summarize()
