"""CPU-only aggregation, inputs archived as raw scores. Needs Python 3.10+ and NumPy."""
from pathlib import Path
import json, csv, sys, hashlib, argparse
import numpy as np
ROOT=Path(__file__).resolve().parent
DIR=ROOT/'runs'
sys.path.insert(0,str(ROOT.parent))
import corpus

def read(f):
    return json.loads(Path(f).read_text('utf8'))
INDEX = ROOT / 'data' / 'eval_index.csv'

def indexed_datasets():
    """Only IDs, gold choices and stable integer cluster IDs; no question text."""
    parts = {}
    with INDEX.open(encoding='utf-8', newline='') as fp:
        for item in csv.DictReader(fp):
            rows = parts.setdefault(item['split'], [])
            rows.append(dict(example_id=item['id'], answer='ABCD'.index(item['gold']),
                             stem_group=int(item['stem_group'])))
    return parts

def group_ids(rows):
    if 'stem_group' in rows[0]:
        return np.array([r['stem_group'] for r in rows], dtype=np.int64)
    keys = [corpus.key(r) or str(r['example_id']) for r in rows]
    return np.unique(keys, return_inverse=True)[1]

def datasets():
    if '--raw' not in sys.argv:
        return indexed_datasets()
    _,dv,te=corpus.load()
    ext=ROOT.parent/'RecurStudy'/'external'
    return dict(dev=dv,test=te,fresh=read(ROOT/'data/fresh.json'),
                national=read(corpus.DATA/'external.json')+read(corpus.DATA/'extra.json'),
                mtr=read(ext/'mtr.json'),ceval=read(ext/'ceval.json'))

def load(model,split,rows):
    with np.load(DIR/model/f'{split}.npz',allow_pickle=False) as a:
        assert a['ids'].tolist()==[str(r['example_id']) for r in rows]
        assert a['gold'].tolist()==[r['answer'] for r in rows]
        z=a['logits'].astype(float)
        assert z.shape[2]==4 and np.isfinite(z).all()
        return z

def probs(z):
    a=np.exp(z-z.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)

def exits(z,cut,limit,epsilon):
    p=probs(z)
    a=z.argmax(-1)
    top=np.sort(z[:,0],axis=1)
    idx=np.where(top[:,-1]-top[:,-2]>=cut,0,limit)
    for k in range(1,limit):
        same=a[:,k]==a[:,k-1]
        near=np.abs(p[:,k]-p[:,k-1]).max(-1)<=epsilon
        idx=np.where(same&near&(idx>k),k,idx)
    return idx

def calibration(seed,rows):
    z=np.concatenate([load(f'full-{seed}','dev',rows),load(f'aux-pc4-{seed}','dev',rows)],1)
    y=np.array([r['answer'] for r in rows])
    options=[]
    for margin in (0,.5,1,2,3,4,6,8,1e9):
        for limit in range(1,5):
            for epsilon in (-1,.01,.025,.05):
                d=exits(z,margin,limit,epsilon)
                correct=int((z[np.arange(len(d)),d].argmax(-1)==y).sum())
                options.append(dict(margin=margin,limit=limit,epsilon=epsilon,correct=correct,steps=float(d.mean())))
    best=max(v['correct'] for v in options)
    return min((v for v in options if v['correct']>=best-.002*len(y)),key=lambda r:(r['steps'],-r['correct']))

def arm(seed,k,rows,rule):
    result={};cost={};oracle={}
    idx=np.arange(len(rows))
    def load_z(name):return load(f'{name}-{seed}',k,rows)
    result['full']=load_z('full')[:,0]
    result['one']=load_z('one')[:,0]
    z=load_z('damp')
    for j in range(4):result[f'd{j+1}']=z[:,j]
    oracle['inner']=z.argmax(-1)
    if k!='dev':
        dec=np.load(DIR/f'damp-{seed}'/f'{k}_decision.npy',allow_pickle=False)
        p=1/(1+np.exp(-dec.clip(-30,30)))
        for name,c in [('adaptive',.01),('free',0)]:
            budget=(p-np.arange(4)*c).argmax(-1)
            result[name]=z[idx,budget]
            cost[name]=budget+1
    else:
        for name in ('damp','one'):
            key='undamped' if name=='damp' else 'untrained'
            result[key]=load(f'{name}-{seed}-{key}',k,rows)[:,0]
    for name in ['v1','res','pc','belief']:
        for n in (1,4):
            key=f'aux-{name}{n}'
            u=load_z(key)
            result[name+'_'+str(n)]=u[:,-1]
            if n==4:
                for t in range(1,4):result[f'{name}_4.{t}']=u[:,t-1]
                if name=='pc':
                    z=np.concatenate([result['full'][:,None],u],1)
                    oracle['outer']=z.argmax(-1)
                    if k!='dev':
                        dep=exits(z,rule['margin'],rule['limit'],rule['epsilon'])
                        result['exit']=z[idx,dep]
                        cost['exit']=dep
                    for mode in ['zero','rotate']:
                        result[mode]=load(f'{key}-{seed}-{mode}',k,rows)[:,-1]
                if name=='belief':
                    oracle['belief']=u.argmax(-1)
                    for mode in ['open','latest']:
                        result[mode]=load(f'{key}-{seed}-{mode}',k,rows)[:,-1]
    for n in (1,4):
        key=f'train-pc{n}'
        if (DIR/f'{key}-{seed}'/f'{k}.npz').exists():result[key]=load_z(key)[:,-1]
    return result,cost,oracle

def paired(a,b,groupmap):
    n=int(groupmap.max())+1
    d=a.astype(float)-b.astype(float)
    pooled=d.mean(0)
    sizes=np.bincount(groupmap)
    w=np.bincount(groupmap,weights=pooled)
    rng=np.random.default_rng(62194)
    values=[]
    for _ in range(50):
        sample=rng.integers(0,n,(200,n))
        values.append(w[sample].sum(1)/sizes[sample].sum(1))
    q=np.quantile(np.concatenate(values)*100,[.0125,.025,.975,.9875]).round(4).tolist()
    return dict(pp=round(float(100*d.mean()),4),ci95=q[1:3],ci975=[q[0],q[3]],
        each=(d.mean(1)*100).round(4).tolist(),fixed=(a&~b).sum(1).tolist(),spoiled=(b&~a).sum(1).tolist())

def metrics(pred,y):
    p=probs(pred)
    ce=-np.log(np.take_along_axis(p,y[None,:,None],axis=2).clip(min=1e-24))
    hot=np.eye(4)[y][None]
    hits=pred.argmax(-1)==y[None]
    return dict(pct=round(float(hits.mean()*100),4),counts=hits.sum(1).tolist(),
                seed_pct=(hits.mean(1)*100).round(4).tolist(),nll=round(float(ce.mean()),5),
                brier=round(float(((p-hot)**2).sum(-1).mean()),5))

PAIRS=[('d4','one'),('d4','d1'),('d4','full'),('d1','one'),('d2','d1'),('d3','d1'),('adaptive','d1'),
       ('adaptive','one'),('free','d1'),('pc_4','pc_1'),('pc_4','pc_4.1'),('pc_4','res_4'),
       ('pc_4','full'),('pc_1','full'),('pc_4','zero'),('pc_4','rotate'),('exit','full'),('exit','pc_4'),
       ('res_4','res_1'),('v1_4','v1_1'),('one','full'),('belief_4','belief_1'),
       ('belief_4','belief_4.1'),('belief_4','open'),('belief_4','latest'),('belief_4','full')]
def build(seeds=(42,43,44)):
    parts=datasets()
    rules={s:calibration(s,parts['dev']) for s in seeds}
    out=dict(seeds=seeds,rules=rules,datasets={})
    fd=open(ROOT/'predictions.csv','w',newline='',encoding='utf-8-sig')
    writer=csv.writer(fd)
    allcols=None
    for k,rows in parts.items():
        y=np.array([r['answer'] for r in rows])
        gidx=group_ids(rows)
        arms=[arm(s,k,rows,rules[s]) for s in seeds]
        common=[key for key in arms[0][0] if all(key in a[0] for a in arms)]
        mat={key:np.stack([z[0][key] for z in arms]) for key in common}
        hits={key:z.argmax(-1)==y for key,z in mat.items()}
        result={key:metrics(z,y) for key,z in mat.items()}
        single={key:metrics(z[None],y) for key,z in arms[0][0].items() if key not in common}
        oracle={};changes={}
        for label in ('inner','outer','belief'):
            choices=np.stack([a[2][label] for a in arms])
            oracle[label]=round(float((choices==y[None,:,None]).any(-1).mean()*100),4)
            changes[label]=round(float((choices!=choices[:,:,:1]).any(-1).mean()*100),4)
        pairs={a+'-'+b:paired(hits[a],hits[b],gidx) for a,b in PAIRS if a in mat and b in mat}
        cost={}
        for var in arms[0][1]:
            val=np.stack([x[1][var] for x in arms])
            cost[var]=dict(mean=round(float(val.mean()),5),counts=[np.bincount(u,minlength=5).tolist() for u in val])
        suffixes=['adaptive','free','exit']
        if allcols is None:
            allcols=[m for m in common if m not in ['undamped','untrained']]+suffixes
            writer.writerow(['split','id','seed','gold']+allcols+[k+'_steps' for k in suffixes])
        for seed,(r,c,_) in zip(seeds,arms):
            chars={key:np.array(list('ABCD'))[v.argmax(-1)] for key,v in r.items()}
            for j,row in enumerate(rows):
                writer.writerow([k,row['example_id'],seed,'ABCD'[y[j]]]+[chars[name][j] if name in chars else '' for name in allcols]+
                                [c[name][j] if name in c else '' for name in suffixes])
        out['datasets'][k]=dict(n=len(y),stems=len(np.unique(gidx)),metrics=result,paired=pairs,oracle=oracle,
                                changed_at_least_once=changes,steps=cost,seed42_only=single)
        print(k,[(name,v['pct']) for name,v in result.items() if name in ['full','one','d1','d4','pc_1','pc_4','exit']])
    fd.close()
    out['training']={}
    for f in sorted(DIR.glob('*.json')):
        a=read(f)
        if 'history' not in a:continue
        rec=a['history']
        out['training'][f.stem]=dict(sec=round(sum(h['seconds'] for h in rec),3),peak=max(h['peak'] for h in rec),epoch=a['chosen'],
            params=a['params'],layer_tokens=sum(h.get('layer_tokens',0) for h in rec))
    (ROOT/'summary.json').write_bytes(json.dumps(out,ensure_ascii=False,indent=1).encode())
if __name__=='__main__':build()
