"""Recreate the earlier split, then partition remaining MTR-QA questions for this round. Never read target rationales into the model.
Source: https://doi.org/10.57760/sciencedb.23774 v1, Wang Qiang et al., CC BY-SA 4.0.
Derived subset reserialized and filtered. The original file stays outside the project.
"""
from collections import Counter,defaultdict
import hashlib,json,re,random,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import corpus
raw=Path(sys.argv[1]).read_bytes()
assert hashlib.md5(raw).hexdigest()=='6551c4f5324940b09f358684fd3f1577'
rows=json.loads(raw.decode('utf8'))
assert len(rows)==24313
ref=[r for group in corpus.load() for r in group]
for f in ['external','extra']:ref+=json.loads((corpus.DATA/(f+'.json')).read_text(encoding='utf8'))
ref+=json.loads((here.parent/'RecurStudy'/'external'/'ceval.json').read_text(encoding='utf8'))
def norm(s):return corpus.key(dict(text=s))
def key(r):return norm(r['text']+r['question'])
def choices(r):return '|'.join(sorted(norm(re.sub('^[A-D][、.．:：]','',s.strip())) for s in r['options']))
def grams(s):return {s[i:i+6] for i in range(len(s)-5)}
exact=set();opts=set();posts=defaultdict(list);lens=[]
def save(r):
    t=key(r);exact.add(t)
    if len(norm(r['text']))>=28:exact.add(norm(r['text']))
    o=choices(r)
    if len(o)>=19:opts.add(o)
    g=grams(t) if len(t)>=25 else set()
    if g:
        for token in g:posts[token].append(len(lens))
        lens.append(len(g))
for e in ref:save(e)
def reject(r):
    s=key(r)
    if s in exact:return 'exact'
    if choices(r) in opts:return 'choices'
    if len(s)<25:return ''
    g=grams(s);ctr=Counter()
    for token in g:ctr.update(posts.get(token,()))
    for j,n in ctr.items():
        if n>=.65*(len(g)+lens[j]-n) or n>=max(21,.82*min(len(g),lens[j])):return 'near'
    return ''
cfg={'逻辑推理':('logic',1024),'数理推理':('math',256),'语义推理':('semantic',256)}
clean=defaultdict(list);errors=Counter()
for i,row in enumerate(rows):
    k=row['label']
    if k not in cfg:continue
    if row['answer'] not in list('ABCD'):errors['multi']+=1;continue
    a=row['question'].strip()
    parts=re.split(r'([A-D])、',a)
    if len(parts)!=9 or parts[0].strip() or parts[1::2]!=list('ABCD') or not all(s.strip() for s in parts[2::2]):
        errors['bad_choices']+=1;continue
    stem=row['instruction'].strip()
    if re.search(r'(如下图|如图所示|下图所示|图中所示|如下表|如下图所示|正确答案为[ABCD]|答案[:：]\s*[ABCD])',stem) or not stem:
        errors['suspect']+=1;continue
    r=dict(example_id=f'mtr-{i}',text=stem,question='',options=[s.strip() for s in parts[2::2]],
           group=cfg[k][0],difficulty=row['difficulty'],answer='ABCD'.index(row['answer']))
    reason=reject(r)
    if reason:errors[reason]+=1;continue
    clean[k].append(r);save(r)
sample=[];randomizer=random.Random(20261214)
for k,(_,n) in cfg.items():sample.extend(randomizer.sample(clean[k],n))
assert len(sample)==1536

old=json.loads((here.parent/'RecurStudy'/'external'/'mtr.json').read_text('utf8'))
assert old==sample
blocked={r['example_id'] for r in sample}
def split(k):
    out=[r for r in clean[k] if r['example_id'] not in blocked]
    random.Random(70139).shuffle(out)
    return out
logic=split('逻辑推理')
semantic=split('语义推理')
# Additional check for shared longer cases across the proposed new partitions.
def prefix(r):
    return norm(r['text'])[:48]
reserved={prefix(r) for r in ref+old if len(prefix(r))==48}
def first_unique(rows):
    out=[]
    for r in rows:
        p=prefix(r)
        if len(p)==48:
            if p in reserved:continue
            reserved.add(p)
        out.append(r)
    return out
logic=first_unique(logic)
semantic=first_unique(semantic)
print(len(logic),len(semantic))
parts={'fresh':logic[:1024],'aux':logic[1024:4096]+semantic[:2048]}
assert len(parts['aux'])==5120
manifest={}
manifest.update(source='https://doi.org/10.57760/sciencedb.23774',md5=hashlib.md5(raw).hexdigest(),license='CC BY-SA 4.0',credit='Wang Qiang, Jiang Chenglin, Ma Ning et al., MTR-QA, Science Data Bank, v1, 2025',changes='discarded earlier test, deduplicated, filtered, partitioned; removed rationales',seed=70139,previous_heldout=len(old),filtered=errors,eligible_logic=len(logic),eligible_semantic=len(semantic))
assert len(set(r['example_id'] for rows in parts.values() for r in rows))==sum(map(len,parts.values()))
(here/'data').mkdir(exist_ok=True)
for k,items in parts.items():
    out=here/'data'/('aux_train.json' if k=='aux' else f'{k}.json')
    out.write_bytes(json.dumps(items,ensure_ascii=False,indent=1).encode())
    manifest[k]=dict(groups=Counter(r['group'] for r in items),n=len(items),sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(here/'data'/'source.json').write_bytes(json.dumps(manifest,ensure_ascii=False,indent=1).encode())
print(manifest)
