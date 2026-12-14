"""Use publicly labelled validation sets only. Plain text choices, no explanations."""
from pathlib import Path
import json,sys,hashlib,urllib.request,re
import pyarrow.parquet as pq
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import corpus
names=['civil_servant','logic','discrete_mathematics','high_school_mathematics']
rev='617524a00b307ff6f9933702f724131fe12ca7ce'
path=Path(sys.argv[1]) if len(sys.argv)>1 else here/'external'/'raw'
path.mkdir(exist_ok=True,parents=True)
(here/'external').mkdir(exist_ok=True)
prev=[row for x in corpus.load() for row in x]
for f in ('external','extra'):prev+=json.loads((corpus.DATA/(f+'.json')).read_text(encoding='utf8'))
norm=lambda x:corpus.key({'text':x})
def signature(q):return ''.join(sorted(norm(s) for s in q['options']))
opts={signature(q) for q in prev}
stems={norm(q['text']+q['question']) for q in prev}
items=[];stats={}
for name in names:
    file=path/(name+'.parquet')
    url='https://huggingface.co/datasets/ceval/ceval-exam/resolve/'+rev+'/'+name+'/val-00000-of-00001.parquet'
    if not file.exists():urllib.request.urlretrieve(url,file)
    rows=pq.read_table(file).to_pylist()
    bad=[];keep=[]
    for r in rows:
        question=r['question'].strip()
        choices=[r[c].strip() for c in 'ABCD']
        assert r['answer'] in list('ABCD') and all(choices)
        o=dict(example_id='ceval-'+name+'-'+str(r['id']),group=name,text=question,question='',options=choices,answer='ABCD'.index(r['answer']))
        if norm(question) in stems or signature(o) in opts:
            bad.append(r['id']);continue
        keep.append(o);stems.add(norm(question));opts.add(signature(o))
    stats[name]=dict(n=len(rows),kept=len(keep),excluded=bad,url=url,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    items.extend(keep)
    print(name,len(rows),len(keep),bad)
for file,content in [('ceval',items),('ceval_manifest',stats)]:
    (here/'external'/(file+'.json')).write_text(json.dumps(content,ensure_ascii=False,indent=1),encoding='utf8')
