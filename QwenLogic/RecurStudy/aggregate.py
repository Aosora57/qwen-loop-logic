"""Strict same-LoRA and full-update replication. Never count three runs as independent questions."""
from analysis_run import *
from collections import defaultdict
def aggregate(seeds=(42,43,44)):
    torch.set_num_threads(2)
    cfg={};runs=[];times={}
    for seed in seeds:
        parts=splitdata()
        single={}
        for kind in ['prior','locked','full']:
            f=OUT/f'{kind}-s{seed}-main'
            config=rule_for(kind,seed,{'dev':small(f/'dev.npz')})
            single[kind]=collect(f,config,parts)
            single[kind]['national']=combine([single[kind]['exam'],single[kind]['extra']])
            if kind=='locked':cfg[str(seed)]=config
        parts['national']=parts['exam']+parts['extra']
        runs.append(single)
        times[seed]=get(OUT/f'full-s{seed}.json')
    summary=dict(seeds=list(seeds),settings=cfg,datasets={})
    for sample in ['dev','test','national','mtr','mtr_logic','mtr_math','mtr_semantic','ceval']:
        k=sample.split('_')[0]
        mask=np.array([True if sample==k else row['group']==sample.split('_')[1] for row in parts[k]])
        rows=[r for r,use in zip(parts[k],mask) if use]
        target=np.array([r['answer'] for r in rows])
        hits=defaultdict(list);cost=defaultdict(list)
        for seed,s in zip(seeds,runs):
            d=s['locked'][k];z=d['logits'][mask]
            a=s['prior'][k]['logits'][mask,0]
            assert np.max(np.abs(a-z[:,0]))<.05 and np.array_equal(a.argmax(1),z[:,0].argmax(1))
            candidates={'single':a,'full':s['full'][k]['logits'][mask,0]}
            for j in range(z.shape[1]):candidates['R'+str(j+1)]=z[:,j]
            for key in ['linear1','linear2','pc1','pc2']:
                idx=d[key][mask]
                candidates[key]=z[np.arange(len(idx)),idx]
                cost[key].append(float(idx.mean()+1))
            b=cfg[str(seed)]['fixed'];candidates['fixed']=z[:,b-1];cost['fixed'].append(b)
            for name,v in candidates.items():hits[name].append(v.argmax(-1)==target)
            hits['oracle8'].append((z.argmax(-1)==target[:,None]).any(1))
            hits['oracle4'].append((z[:,:4].argmax(-1)==target[:,None]).any(1))
        hits={u:np.stack(v) for u,v in hits.items()}
        measures={u:dict(counts=t.sum(1).tolist(),pct=pc(t),seed_pct=[pc(row) for row in t],sample_sd=round(float(t.mean(1).std(ddof=1)*100),3)) for u,t in hits.items()}
        paired={}
        for a,b in [('full','single'),('R2','single'),('R3','single'),('R4','single'),('R8','single'),('fixed','single'),('linear1','single'),('pc1','single'),('pc1','linear1')]:
            d=delta(hits[a].mean(0),hits[b].mean(0),rows)
            d.pop('gained');d.pop('lost')
            d['gained_each']=(hits[a]&~hits[b]).sum(1).tolist();d['lost_each']=(~hits[a]&hits[b]).sum(1).tolist()
            paired[a+' - '+b]=d
        summary['datasets'][sample]=dict(n=len(rows),clusters=len(set(map(corpus_key,rows))),results=measures,
            paired=paired,mean_steps={u:round(float(np.mean(val)),5) for u,val in cost.items()})
        print(sample,[measures[k]['pct'] for k in ['single','full','R2','fixed','linear1','pc1']])
    for name in ['single','full','plain','locked','lma','full_lma']:
        if not (OUT/f'{name}-s42.json').exists():continue
        g=get(OUT/f'{name}-s42.json')
        summary.setdefault('training',{})[name]=dict(params=g['tunable'],time=round(sum(a['seconds'] for a in g['history']),3),
            n_tokens=g['tokens']*len(g['history']),peak=max(r['peak_GiB'] for r in g['history']),chosen=g['chosen'],
            dev=[round(r['dev']['acc']*100,3) for r in g['history']])
    summary['full_selected']=[times[s]['chosen'] for s in seeds]
    put(ROOT/'paired_summary.json',summary)
if __name__=='__main__':
    aggregate()
