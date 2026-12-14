"""Recheck headline numbers from saved logits only. Standard library; no GPU or data download."""
from pathlib import Path
import json
from collections import Counter
R=Path(__file__).resolve().parent/'results'
def j(name):return json.loads((R/(name+'.json')).read_text(encoding='utf8'))
def best(v):return max(range(4),key=lambda i:v[i])
def vote(v,i):return best([sum(p[i][c] for p in v) for c in range(4)])
def check():
    total=0
    for part in ('dev','test','exam','extra'):
        ch=j('choices-'+part);tail=j('tailpred-'+part);mix=j('alignedpred-'+part)
        y=ch['gold']
        assert y==tail['gold']==mix['gold']
        methods=j('summary')[part]['methods'];fused=j('aligned_summary')[part]['scores']
        raw=ch['views']['0123']
        for name,scores in dict(raw,**tail['scores']).items():
            key,*seed=name.split('-s')
            assert len(scores)==len(y)
            count=sum(best(p)==a for p,a in zip(scores,y))
            assert count==methods[key]['n_correct'][int(seed[0])-42 if seed else 0]
        for name,info in fused.items():
            if name=='raw4':
                streams=[v['raw'] for v in ch['views'].values()]
                hits=[sum(vote(streams,i)==a for i,a in enumerate(y))]
            else:
                hits=[]
                for s in [42,43,44]:
                    k=f'{name}-s{s}'
                    streams=[mix[k]] if name.startswith('aligned') else [v[k] for v in ch['views'].values()]
                    hits.append(sum(vote(streams,i)==a for i,a in enumerate(y)))
            assert hits==info['n_correct']
        total+=len(y)
        print(part,len(y),'verified')
    for filename,field in [('summary','methods'),('aligned_summary','scores')]:
        data=j(filename)
        for key,v in data['national'][field].items():
            m=[a+b for a,b in zip(data['exam'][field][key]['n_correct'],data['extra'][field][key]['n_correct'])]
            assert m==v['n_correct']
            assert abs(100*sum(m)/(93*len(m))-v['mean_pct'])<.00051
    print('ok',total)
def show_examples():
    wins=[];loss=[];n=0
    for part in ['exam','extra']:
        ch=j('choices-'+part);mix=j('alignedpred-'+part)
        for i,y in enumerate(ch['gold']):
            n+=1
            pred=''.join('ABCD'[best(v['raw'][i])] for v in ch['views'].values())
            preds=''.join('ABCD'[best(mix[f'aligned3-s{s}'][i])] for s in (42,43,44))
            info=(n,ch['ids'][i],pred,preds,'ABCD'[y])
            if pred[0]!='ABCD'[y] and preds=='ABCD'[y]*3:wins.append(info)
            if pred[0]=='ABCD'[y] and 'ABCD'[y] not in preds:loss.append(info)
    print('raw->correct',wins[:3],'raw->miss',loss[:3])
if __name__=='__main__':check();show_examples()
