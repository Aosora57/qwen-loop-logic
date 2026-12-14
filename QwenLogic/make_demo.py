import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text(encoding='utf8'))
def compact(views,pooled):
    def choose(row,kind):
        return [row[f'{kind}-s{i}'] for i in (42,43,44)]
    return dict(orders=[dict(base=v['raw'],single=choose(v,'compare1'),loop=choose(v,'compare3')) for v in views.values()],
                fusion=dict(single=choose(pooled,'aligned1'),loop=choose(pooled,'aligned3')))
def main():
    items=[]
    for split,f in [('exam','external'),('extra','extra')]:
        rows=read('data/'+f+'.json')
        scores=read(f'results/choices-{split}.json')
        early=read(f'results/alignedpred-{split}.json')
        for i,e in enumerate(rows):
            assert e['answer']==early['gold'][i]==scores['gold'][i] and e['example_id']==scores['ids'][i]
            views={k:{m:x[i] for m,x in v.items()} for k,v in scores['views'].items()}
            pooled={k:x[i] for k,x in early.items() if k.startswith('aligned')}
            e.update(compact(views,pooled))
            e['paper']={'ds':'地市','fs':'副省','zf':'执法'}[e['source'].split('.html')[0][-2:]]
            items.append(e)
    payload=json.dumps(items,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003C')
    template=(ROOT/'viewer.template.html').read_text(encoding='utf8')
    assert template.count('__DATASET__')==1 and len(items)==93
    (ROOT/'viewer.html').write_text(template.replace('__DATASET__',payload),encoding='utf8')
if __name__=='__main__':main()
