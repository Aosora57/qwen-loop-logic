"""Final predictions from dev-selected models. Gold labels used only after prediction."""
import argparse, json, time
from pathlib import Path
import torch
from options import Compare,read,features,evaluate,calibrate,OUT
SEEDS=[42,43,44]
ROT=['','_1230','_2301','_3012']

def save(name,obj):
    (OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def weights(name):
    return torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True)
def compare_models(device):
    nets={}
    for passes in (1,3,-3):
        for seed in SEEDS:
            net=Compare(passes)
            name=f'compare{passes}-s{seed}'
            net.load_state_dict(weights(name))
            nets[name]=net.to(device).eval()
    return nets
@torch.no_grad()
def one(data,nets,stats,device):
    x,z,_=features(data,stats,device)
    scores={'raw':data['z'],'calibrated':z.cpu()}
    for k,net in nets.items():scores[k]=evaluate(net,x,z).cpu()
    return scores
def save_choices(sets,device):
    nets=compare_models(device)
    stats=weights('stats')
    for split in sets:
        result={}
        for r in ROT:
            name=split+r
            data=read(name)
            out=one(data,nets,stats,device)
            order=torch.tensor(data['order'])
            if not r:
                result=dict(ids=data['ids'],gold=data['y'].tolist(),views={})
            assert data['ids']==result['ids'] and order[data['y']].tolist()==result['gold']
            result['views'][''.join(map(str,data['order']))]={k:z[:,order.argsort()].tolist() for k,z in out.items()}
            if name=='dev':
                for k,v in out.items():
                    if k.startswith('compare'): assert (v.argmax(1)==weights(k+'-dev').argmax(1)).float().mean()>.999
        save('choices-'+split,result)
        print('saved choice scores',split,flush=True)

def save_tails(sets):
    from tail import corpus_state,RecurrentTail,base,predict,restore
    tok,lm=base()
    models={}
    for runs in (1,2):
        for seed in SEEDS:
            key=f'tail{runs}-s{seed}'
            net=RecurrentTail(lm)
            meta=json.loads((OUT/(key+'.json')).read_text())
            assert meta['passes']==runs and meta['rank']==16
            restore(net,OUT/(key+'.pt'))
            models[key]=(net,runs,meta['alpha'])
    raw=RecurrentTail(lm)
    for split in sets:
        data=corpus_state(split,'cuda')
        pred=predict(raw,data,1)
        assert (pred-data[2]).abs().max()<.05
        scores={'repeat_untrained':predict(raw,data,2).cpu().tolist()}
        for name,(net,d,a) in models.items():
            z=predict(net,data,d,a).cpu()
            if split=='dev':
                assert float((z-weights(name+'-dev')).abs().max())<.05
            scores[name]=z.tolist()
        save('tailpred-'+split,dict(gold=data[1].cpu().tolist(),scores=scores))
        print('saved decoder scores',split,flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=['choices','tail'])
    p.add_argument('--sets',nargs='+',default=['dev','exam','test'])
    a=p.parse_args()
    if a.which=='choices':save_choices(a.sets,'cuda')
    else:save_tails(a.sets)
