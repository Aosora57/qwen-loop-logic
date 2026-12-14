"""Paired inference, same-key comparisons; no policy or checkpoint selection on external results."""
from halt import *
import csv
SEED=42
FAMILY=('raw','base','prior','single','full','plain','lma','locked','full_lma')
def pc(x):return round(float(np.mean(x))*100,4)
def delta(aa,bb,rows):
    # Coordinates are paired before replicating stem clusters. Bootstrap the mean per question.
    d=np.asarray(aa,dtype=float)-np.asarray(bb,dtype=float)
    keys=[corpus_key(r) for r in rows]
    _,idx=np.unique(keys,return_inverse=True)
    n=int(idx.max())+1
    w=np.bincount(idx,weights=d);count=np.bincount(idx)
    rng=np.random.default_rng(846)
    pos=np.where(w!=0)[0]
    if len(pos)==0:
        lo=hi=0.
    else:
        sims=[]
        for _ in range(25):
            sample=rng.integers(0,n,(200,n))
            sims.extend(w[sample].sum(1)/count[sample].sum(1))
        lo,hi=np.quantile(sims,[.025,.975])*100
    return dict(pp=pc(d),ci95=[round(float(lo),3),round(float(hi),3)],gained=int((d>0).sum()),lost=int((d<0).sum()))
def corpus_key(r):
    import corpus
    return corpus.key(r) or str(r['example_id'])
def rule_for(kind,seed,main):
    path=OUT/f'{kind}-s{seed}-main'
    if (path/'rules.json').exists():return get(path/'rules.json')
    return dict(fixed=1+int((main['dev']['logits'].argmax(-1)==main['dev']['gold'][:,None]).mean(0).argmax()),rules={})
def combine(records):
    return {key:np.concatenate([a[key] for a in records]) for key in records[0]}
def collect(folder,config,parts):
    values={}
    for k in parts:
        if k=='gatefit':continue
        z=small(folder/(k+'.npz'))
        assert z['ids'].tolist()==[str(r['example_id']) for r in parts[k]]
        assert z['gold'].tolist()==[r['answer'] for r in parts[k]]
        for name,rule in config['rules'].items():
            p=np.load(folder/(name[:-1]+'-'+k+'.npy'))
            z[name]=apply(p,rule)
            z[name+'_p']=p
        values[k]=z
    return values
def load_all(seed):
    parts=splitdata()
    all_data={};cfg={}
    for kind in FAMILY:
        f=OUT/f'{kind}-s{seed}-main'
        if not (f/'counts.json').exists():continue
        config=rule_for(kind,seed,{'dev':small(f/'dev.npz')})
        z=collect(f,config,parts)
        for mode in ['off','recent']:
            other=OUT/f'{kind}-s{seed}-{mode}'
            if not (other/'counts.json').exists():continue
            for k in z:
                if (other/(k+'.npz')).exists():
                    t=small(other/(k+'.npz'));assert (t['ids']==z[k]['ids']).all()
                    assert np.allclose(z[k]['logits'][:,0],t['logits'][:,0],atol=1.e-4)
                    z[k][mode]=t['logits']
        cfg[kind]=config
        z['national']=combine([z['exam'],z['extra']])
        all_data[kind]=z
    parts['national']=parts['exam']+parts['extra']
    extra={}
    for k,field in [('mtr','group'),('mtr','difficulty'),('ceval','group')]:
        for group in sorted(set(a[field] for a in parts[k])):
            keys=np.array([r[field]==group for r in parts[k]])
            label=k+'_'+group
            extra[label]=[r for r in parts[k] if r[field]==group]
            for v in all_data.values():v[label]={f:t[keys] for f,t in v[k].items()}
    parts.update(extra)
    return parts,all_data,cfg
def predictions(r,c):
    z=r['logits'];x=z.argmax(-1)
    scores={f'R{i+1}':x[:,i] for i in range(x.shape[1])}
    scores['fixed']=scores['R'+str(c['fixed'])]
    if 'off' in r:
        scores['off2']=r['off'][:,1].argmax(-1)
        scores['off4']=r['off'][:,3].argmax(-1)
    if 'recent' in r:scores['recent4']=r['recent'][:,3].argmax(-1)
    for name in c['rules']:scores[name]=x[np.arange(len(x)),r[name]]
    return scores
def report(seed=42):
    parts,records,cfg=load_all(seed)
    final=dict(seed=seed,config=cfg,datasets={})
    fout=(ROOT/f'predictions-{seed}.csv').open('w',encoding='utf-8-sig',newline='')
    w=csv.writer(fout);w.writerow(['dataset','id','gold','model']+['R'+str(i+1) for i in range(8)]+['fixed_depth','fixed_answer','linear1_depth','linear1_answer','pc1_depth','pc1_answer'])
    for k,rows in parts.items():
        if k in ('gatefit','exam','extra'):continue
        hits={};metrics={}
        for name,v in records.items():
            dat=v[k];z=dat['logits'];y=dat['gold'];p=z.argmax(-1);ix=np.arange(len(rows))
            c=cfg[name]
            scores=predictions(dat,c)
            if k in ('dev','test','national','mtr','ceval'):
                for i,r in enumerate(rows):
                    a=[k,str(r['example_id']),'ABCD'[y[i]],name]
                    a+=['ABCD'[j] for j in p[i]]+['']*(8-p.shape[1])
                    a+=[c['fixed'],'ABCD'[scores['fixed'][i]]]
                    for method in ['linear1','pc1']:
                        a+=([int(dat[method][i])+1,'ABCD'[scores[method][i]]] if method in scores else ['',''])
                    w.writerow(a)
            hits[name]={b:j==y for b,j in scores.items()}
            h=p==y[:,None]
            ce=nll(z,y)
            m=dict(accuracy={key:pc(x) for key,x in hits[name].items()},n_correct=[int(t) for t in h.sum(0)],
                   nll=np.round(ce.mean(0),5).tolist())
            if z.shape[1]>1:
                m.update(oracle4=pc(h[:,:4].any(1)),oracle8=pc(h.any(1)),unchanged4=pc((p[:,:4]==p[:,:1]).all(1)),persistently_wrong4=pc((p[:,:4]==p[:,:1]).all(1)&~h[:,0]),policy={})
            for method in c['rules']:
                d=dat[method]
                weights=np.bincount(d,minlength=8)/len(d)
                a=float(h[ix,d].mean())
                m['policy'][method]=dict(mean=round(float(d.mean()+1),4),pct=pc(h[ix,d]),hist=np.bincount(d,minlength=8).tolist(),nll=round(float(ce[ix,d].mean()),4),vs_random_pp=round(float(a-h.mean(0)@weights)*100,4))
            metrics[name]=m
        comparisons={}
        if k in ('test','national','mtr','ceval','mtr_logic','mtr_math','mtr_semantic'):
            def diff(a,m,b,l):
                if m in hits.get(a,{}) and l in hits.get(b,{}):
                    comparisons[f'{a}.{m} - {b}.{l}']=delta(hits[a][m],hits[b][l],rows)
            diff('full','R1','prior','R1');diff('full','R1','single','R1')
            diff('prior','R1','raw','R1');diff('full','R1','raw','R1')
            for name in ['lma','locked','full_lma','plain']:
                if name not in hits:continue
                base='full' if name.startswith('full') else 'prior'
                for method in ['R2','fixed','linear1','pc1','R4']:
                    diff(name,method,name,'R1')
                    diff(name,method,base,'R1')
                diff(name,'R2',name,'off2')
                diff(name,'R4',name,'recent4')
                diff(name,'linear1',name,'fixed')
                diff(name,'pc1',name,'linear1')
            for method in ['R1','R2','R3','R4','fixed']:
                diff('lma',method,'plain',method)
                diff('full_lma',method,'lma',method)
        final['datasets'][k]=dict(n=len(rows),clusters=len(set(map(corpus_key,rows))),models=metrics,paired=comparisons)
        if k in ('test','national','mtr','ceval'):print(k,[(m,t['accuracy']['fixed']) for m,t in metrics.items()])
    fout.close()
    put(ROOT/f'summary-{seed}.json',final)
if __name__=='__main__':
    report(int(sys.argv[1]) if len(sys.argv)>1 else 42)
