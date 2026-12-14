"""Aggregate by question, pair by stem. No selection on test or national answers."""
from policy import *
from pathlib import Path
import argparse
OLD=HERE.parent/'results'
def model_sets(split,seeds):
    a=read(OLD/f'choices-{split}.json')
    t=read(OLD/f'tailpred-{split}.json')
    m=read(OLD/f'alignedpred-{split}.json')
    assert a['gold']==t['gold']==m['gold']
    seq=lambda key:np.array([t['scores'][f'{key}-s{s}'] for s in seeds])
    result={'original':np.array(a['views']['0123']['raw'])[None],
            'L3-r16':seq('tail1'),'repeat3x2':seq('tail2')}
    for k in ['L6-r8','L12-r4','L12-r16','L28-r16']:
        result[k]=np.array([read(D/f'{k}-s{s}.json')['pred'][split] for s in seeds])
    result['aligned1']=np.array([m[f'aligned1-s{s}'] for s in seeds])
    loop=read_traj(split,seeds)
    for i in range(4):result['loop'+str(i+1)]=loop[:,:,i,:]
    cfg=read(HERE/'rules.json')
    z=signals(loop[:,:,:4])['stable_gap']
    e=choose(z,cfg['policies']['stable_gap_screen']['threshold'])
    result['adaptive']=np.take_along_axis(loop,e[:,:,None,None],axis=2).squeeze(2)
    return result
def probs(scores):
    v=scores-scores.max(-1,keepdims=True);p=np.exp(v)
    return p/p.sum(-1,keepdims=True)
def acc(data,rows):
    gold=truth(rows)
    predictions={k:x.argmax(-1) for k,x in data.items()}
    hits={k:(x==gold).mean(0) for k,x in predictions.items()}
    out=dict(n=len(gold),groups=len(set(keys(rows))),models={},diffs={})
    for k,x in predictions.items():
        p=probs(data[k])
        out['models'][k]=dict(mean=percent(hits[k]),correct=(x==gold).sum(1).tolist(),
              nll=round(float(-np.log(np.take_along_axis(p,gold[None,:,None],axis=-1).clip(1e-20)).mean()),5),
              confidence=percent(p.max(-1)))
    for a,b in [('L6-r8','L3-r16'),('L12-r4','L3-r16'),('L12-r16','L12-r4'),('L28-r16','L12-r16'),
                ('L28-r16','original'),('L28-r16','aligned1'),('L28-r16','L3-r16'),
                ('adaptive','L6-r8'),('loop4','L6-r8'),('adaptive','loop1')]:
        out['diffs'][a+' vs '+b]=paired(hits[a]-hits[b],keys(rows))
    return out
def finalize():
    parts=pieces()
    all_z={k:model_sets(k,SEEDS) for k in parts}
    parts['national']=parts['exam']+parts['extra']
    all_z['national']={k:np.concatenate([all_z['exam'][k],all_z['extra'][k]],axis=1) for k in all_z['exam']}
    out={}
    for k,rows in parts.items():
        s=acc(all_z[k],rows)
        out[k]=s
        print(k,s['n'],{m:v['mean'] for m,v in s['models'].items()})
        if k in ('national','test'):print('CI',s['diffs']['L28-r16 vs original'],s['diffs']['L28-r16 vs aligned1'])
    put('depth_summary.json',out)
    with (HERE/'answers.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['split','id','gold','seed']+list(all_z['dev']))
        for k in ['dev','test','exam','extra']:
            for i,row in enumerate(parts[k]):
                for j,seed in enumerate(SEEDS):
                    wr.writerow([k,row['example_id'],'ABCD'[row['answer']],seed]+['ABCD'[a[min(j,len(a)-1),i].argmax()] for a in all_z[k].values()])
    table={}
    for n in ('L6-r8','L12-r4','L12-r16','L28-r16'):
        group=[read(D/f'{n}-s{s}.json') for s in SEEDS]
        table[n]=dict(params=group[0]['trainable'],chosen=[e['chosen'] for e in group],
            val_pct=np.round(np.mean([[t['acc'] for t in e['history']] for e in group],axis=0)*100,3).tolist(),
            val_loss=np.round(np.mean([[t['loss'] for t in e['history']] for e in group],axis=0),4).tolist(),
            seconds=[e['history'][-1]['seconds'] for e in group],
            peak=max(e['peak_GiB'] for e in group))
    put('epochs.json',table)
if __name__=='__main__':finalize()
