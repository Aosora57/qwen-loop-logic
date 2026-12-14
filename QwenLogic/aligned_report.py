import numpy as np,json,corpus
from report import paired,pct,load,OUT,SEEDS,ROOT
def merge_scores(split):
    pred=load('choices-'+split)
    early=load('alignedpred-'+split)
    assert early['gold']==pred['gold']
    y=np.array(early['gold'])
    views=pred['views'].values()
    s={'raw4':np.stack([np.array(v['raw']) for v in views]).mean(0)[None]}
    assert (s['raw4'][0].argmax(-1)==np.array(early['raw_calibrated']).argmax(-1)).all()
    for k in ['compare1','compare3','aligned1','aligned3']:
        if k.startswith('compare'):
            s[k]=np.mean([[v[f'{k}-s{i}'] for i in SEEDS] for v in views],0)
        else:
            s[k]=np.array([early[f'{k}-s{i}'] for i in SEEDS])
    return {k:(p.argmax(-1)==y) for k,p in s.items()}
def main():
    _,dev,test=corpus.load()
    datasets={'dev':dev,'test':test,'exam':json.load(open('data/external.json',encoding='utf8')),
              'extra':json.load(open('data/extra.json',encoding='utf8'))}
    out={}
    vals={s:merge_scores(s) for s in datasets}
    datasets['national']=datasets['exam']+datasets['extra']
    vals['national']={k:np.concatenate([vals['exam'][k],vals['extra'][k]],axis=1) for k in vals['exam']}
    for part,items in datasets.items():
        v=vals[part];keys=[corpus.key(r) for r in items]
        out[part]=dict(scores={k:dict(mean_pct=pct(h),n_correct=h.sum(-1).tolist()) for k,h in v.items()},
           diffs={a+' vs '+b:paired(v[a].mean(0)-v[b].mean(0),keys) for a,b in [('aligned3','raw4'),('aligned3','aligned1'),('aligned3','compare3'),('compare3','raw4')]})
        print(part,[pct(z) for z in v.values()])
        if part in ('test','national'):print(out[part]['diffs'])
    (OUT/'aligned_summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
