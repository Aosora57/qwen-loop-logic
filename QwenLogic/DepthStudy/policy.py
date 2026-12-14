"""Post hoc, frozen-trajectory exit selection. No test labels used for tuning.
Use current or earlier scores only. Bootstrap resamples question-stem clusters."""
import sys, json, csv, argparse, hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import corpus
from report import paired
D=HERE/'depth'
SEEDS=(42,43,44)
def read(path):return json.loads(path.read_text(encoding='utf8'))
def put(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def pieces():
    _,dev,test=corpus.load()
    return dict(dev=dev,test=test,exam=read(corpus.DATA/'external.json'),extra=read(corpus.DATA/'extra.json'))
def keys(rows):return [corpus.key(r) for r in rows]
def truth(rows):return np.array([r['answer'] for r in rows])
def percent(a):return round(float(np.mean(a))*100,3)
def series(x):return [percent(t) for t in np.moveaxis(x,-1,0)]
def read_traj(part,seeds,model='loop6'):
    return np.stack([torch.load(D/f'{model}-s{s}-{part}.pt',map_location='cpu',weights_only=True).numpy() for s in seeds])
def signals(scores):
    # [seed,example,depth,choice]. KL is D(current || previous).
    p=scores.astype(np.float64)
    p-=p.max(-1,keepdims=True);p=np.exp(p);p/=p.sum(-1,keepdims=True)
    ordered=np.sort(p,axis=-1)
    gap=ordered[...,-1]-ordered[...,-2]
    pred=p.argmax(-1)
    prev=np.concatenate([p[:,:,:1],p[:,:,:-1]],axis=2)
    kl=(p*(np.log(p+1e-12)-np.log(prev+1e-12))).sum(-1)
    kl[:,:,0]=np.inf
    same=prev.argmax(-1)==pred
    same[:,:,0]=False
    return {'stable_gap':np.where(same,gap,-np.inf),'gap':gap,'kl':-kl}
def choose(a,threshold):
    # first threshold crossing; final allowed state is a forced exit
    eligible=a>=threshold;eligible[...,-1]=True
    return eligible.argmax(-1)
def collect(array,stop):
    return np.take_along_axis(array,stop[...,None],axis=-1)[...,0]
def bootstrap_weight(rows,draws=2400):
    _,idx=np.unique(keys(rows),return_inverse=True)
    groups=int(max(idx))+1
    rng=np.random.default_rng(2188)
    w=rng.multinomial(groups,[1/groups]*groups,size=draws)
    w=w[:,idx].astype(float)
    return w/w.sum(1,keepdims=True)
def search(traces,rows):
    logits=traces[:,:,:4]
    hits=logits.argmax(-1)==truth(rows)[None,:,None]
    best=int(np.argmax(hits.mean((0,1))))+1
    boot=bootstrap_weight(rows)
    policies={}
    for name,a in signals(logits).items():
        grid=np.linspace(0.,1.,51) if name!='kl' else -np.r_[0.,np.geomspace(1e-7,2.,50)]
        if name=='kl':grid=np.r_[-100.,grid,1.]
        else:grid=np.r_[grid,1.01]
        depths=np.stack([choose(a,cut) for cut in grid])
        wins=np.stack([collect(hits,d) for d in depths])
        acc=wins.mean((1,2))
        depth=depths.mean((1,2))+1
        diff=(hits[:,:,-1].astype(float)[None]-wins.astype(float)).mean(1)
        upper=np.quantile(boot@diff.T,.95,axis=0)
        for mode,loss in [('screen',upper),('point',diff.mean(1))]:
            valid=np.flatnonzero(loss<=.01000001)
            i=min(valid,key=lambda k:(depth[k],-acc[k],upper[k]))
            policies[name+'_'+mode]=dict(signal=name,threshold=float(grid[i]),dev_pct=round(100*float(acc[i]),3),
                dev_steps=round(float(depth[i]),4),dev_upper_loss_pp=round(100*float(upper[i]),3))
    return dict(reference=4,dev_fixed=best,tolerance_pp=1,policies=policies)
def analyze(logits,rows,cfg,span=6):
    gold=truth(rows);hits=logits.argmax(-1)==gold[None,:,None]
    p=logits.argmax(-1);ref=hits[:,:,3];first=hits[:,:,0]
    perf=dict(n=len(rows),groups=len(set(keys(rows))),rounds_pct=series(hits),seeds_correct=hits.sum(axis=1).tolist(),
              ever_correct_4=percent(hits[:,:,:4].any(-1)),ever_correct_8=percent(hits.any(-1)),
              improved_1_to_4=(ref & ~first).sum(1).tolist(),harmed_1_to_4=(first & ~ref).sum(1).tolist(),
              improved_4_to_8=(hits[:,:,7]&~ref).sum(1).tolist(),harmed_4_to_8=(~hits[:,:,7]&ref).sum(1).tolist(),
              never_changed_4=percent((p[:,:,:4]==p[:,:,:1]).all(-1)),
              fixed4_vs_1=paired(ref.mean(0)-first.mean(0),keys(rows)),policies={})
    signal=signals(logits[:,:,:4])
    for k,v in cfg['policies'].items():
        t=choose(signal[v['signal']],v['threshold'])
        selected=collect(hits,t)
        freq=np.bincount(t.ravel(),minlength=4)/t.size
        expected=float(hits[:,:,:4].mean((0,1))@freq)*100
        perf['policies'][k]=dict(pct=percent(selected),correct=selected.sum(1).tolist(),
            mean_steps=round(float(t.mean()+1),4),exit_rates=np.round(freq*100,3).tolist(),
            mean_block_count=round(float(28+span*t.mean()),3),
            equivalent_random_pct=round(expected,3),beats_random_pp=round(percent(selected)-expected,3),
            vs4=paired(selected.mean(0)-ref.mean(0),keys(rows)),
            vs_fixed_by_dev=paired(selected.mean(0)-hits[:,:,cfg['dev_fixed']-1].mean(0),keys(rows)))
    return perf
def trace_records(parts,traces,cfg,seeds,filename='trajectories.csv'):
    with (HERE/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['split','id','seed','gold']+[f'r{i}' for i in range(1,9)]+['stop','stopped_answer','margin_at_stop'])
        for name,rows in parts.items():
            t=traces[name];p=t.argmax(-1)
            z=signals(t[:,:,:4])
            exit=choose(z['stable_gap'],cfg['policies']['stable_gap_screen']['threshold'])
            for i,r in enumerate(rows):
                for j,s in enumerate(seeds):
                    e=exit[j,i];w.writerow([name,r['example_id'],s,'ABCD'[r['answer']],*['ABCD'[a] for a in p[j,i]],e+1,'ABCD'[p[j,i,e]],round(z['gap'][j,i,e],5)])
def execute(seeds,write=True):
    parts=pieces()
    tr={k:read_traj(k,seeds) for k in parts}
    cfg=search(tr['dev'],parts['dev'])
    if write:
        put('rules.json',cfg)
        trace_records(parts,tr,cfg,seeds)
    parts['national']=parts['exam']+parts['extra']
    tr['national']=np.concatenate((tr['exam'],tr['extra']),1)
    out={k:analyze(tr[k],v,cfg) for k,v in parts.items()}
    if write:put('exits.json',out)
    print('fixed by dev',cfg['dev_fixed'],'primary',cfg['policies']['stable_gap_screen'])
    for k in ('dev','test','national'):
        a=out[k];print(k,a['rounds_pct'],a['policies']['stable_gap_screen'])
    return cfg,out
if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    execute([42] if a.pilot else list(SEEDS),not a.pilot)
