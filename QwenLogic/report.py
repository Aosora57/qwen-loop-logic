"""Paired cluster bootstrap: one observation per stem group, mean of three hits per item."""
from pathlib import Path
import json, numpy as np, csv
from collections import Counter
import corpus
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SEEDS=(42,43,44)
ORDER=['raw','calibrated','repeat_untrained','tail1','tail2','compare-3','compare1','compare3']
def load(name):
    return json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
def series(scores):
    out={}
    for k in ORDER:
        if k in scores:out[k]=np.asarray(scores[k])[None]
        elif k+'-s42' in scores:out[k]=np.asarray([scores[k+'-s'+str(s)] for s in SEEDS])
    return out
def predictions(name):
    raw=load('choices-'+name);tail=load('tailpred-'+name)
    assert raw['gold']==tail['gold']
    y=np.array(raw['gold'])
    assert [r['answer'] for r in PARTS[name]]==raw['gold']
    assert [r['example_id'] for r in PARTS[name]]==raw['ids']
    views=raw['views']
    s=series(dict(**views['0123'],**tail['scores']))
    assert list(s)==ORDER
    rotations={k:np.stack([series(v)[k] for v in views.values()]) for k in series(views['0123'])}
    return y,s,rotations
def pct(v):return round(float(np.mean(v))*100,3)
def paired(values,keys):
    # Difference of mean-per-item 0/1 scores, keep all items on a shared stem together.
    _,g=np.unique(keys,return_inverse=True)
    cnt=np.bincount(g); sums=np.bincount(g,weights=values)
    rng=np.random.default_rng(96309)
    sims=[]
    for _ in range(25):
        indices=rng.integers(0,len(cnt),size=(200,len(cnt)))
        sims.extend(sums[indices].sum(1)/cnt[indices].sum(1))
    return {'pp':pct(values),'ci95':np.round(np.percentile(sims,[2.5,97.5])*100,3).tolist()}
def combine(a,b):
    return (np.concatenate([a[0],b[0]]),{k:np.concatenate((v,b[1][k]),axis=1) for k,v in a[1].items()},
        {k:np.concatenate((v,b[2][k]),axis=2) for k,v in a[2].items()})
def summary(name,dat):
    y,s,rotations=dat
    keys=[corpus.key(e) for e in PARTS[name]]
    result=dict(n=len(y),clusters=len(set(keys)),methods={},diffs={},ordered={},subgroup={})
    predictions={k:v.argmax(-1) for k,v in s.items()}
    hits={k:(v==y[None]).mean(0) for k,v in predictions.items()}
    for k,v in s.items():
        p=predictions[k]
        result['methods'][k]=dict(n_correct=(p==y).sum(-1).tolist(),mean_pct=pct(hits[k]),ensemble_pct=pct(v.mean(0).argmax(-1)==y))
    for a,b in [('compare3','raw'),('compare3','calibrated'),('compare3','compare1'),('compare3','compare-3'),
                ('compare1','raw'),('compare3','tail2'),('tail2','tail1'),('tail2','raw'),('repeat_untrained','raw')]:
        result['diffs'][a+' vs '+b]=paired(hits[a]-hits[b],keys)
    for k,r in rotations.items():
        p=r.argmax(-1)
        result['ordered'][k]=dict(consistency=pct((p==p[0:1]).all(0)),all_four_correct=pct((p==y).all(0)),
            average_accuracy=pct(p==y),mean_logits_accuracy=pct(r.mean(0).argmax(-1)==y))
    if name in ('exam','extra','national'):
        subgroup=np.array([r['shared'] for r in PARTS[name]])
        for mask,label in [(subgroup,'shared'),(~subgroup,'separate')]:
            if mask.any():
                result['subgroup'][label]={'n':int(mask.sum()),**{k:pct(h[mask]) for k,h in hits.items()}}
    with (OUT/(name+'-answers.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['id','source','key']+[k+('_'+str(SEEDS[j]) if len(v)>1 else '') for k,v in predictions.items() for j in range(len(v))])
        for i,(e,answer) in enumerate(zip(PARTS[name],y)):
            wr.writerow([e['example_id'],e.get('source','LogiQA 2.0'),'ABCD'[answer]]+['ABCD'[v[j,i]] for v in predictions.values() for j in range(len(v))])
    return result
if __name__=='__main__':
    tr,d,t=corpus.load()
    PARTS=dict(dev=d,test=t,exam=json.loads((ROOT/'data/external.json').read_text(encoding='utf8')),
        extra=json.loads((ROOT/'data/extra.json').read_text(encoding='utf8')))
    groups={k:predictions(k) for k in PARTS}
    groups['national']=combine(groups['exam'],groups['extra'])
    PARTS['national']=PARTS['exam']+PARTS['extra']
    result={k:summary(k,v) for k,v in groups.items()}
    for k,r in result.items():
        print(k,r['n'],[v['mean_pct'] for v in r['methods'].values()])
        if k in ('test','national'):
            print(r['diffs'])
            print('consistency and rotation pool',[(m,z['consistency'],z['mean_logits_accuracy']) for m,z in r['ordered'].items()])
            print(r['subgroup'])
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
