"""Additional retrospective exam check, including exact case deduplication across paper types.
The parser does not send reference answers or solutions to the model.
"""
import urllib.request as u
from pathlib import Path
import json,re,time,html,hashlib,unicodedata
from collections import Counter,defaultdict
from corpus import DATA,ROOT,load,key
def clean(x):
    return html.unescape(re.sub(r'<[^>]+>','',x)).strip()

def parse(y,kind):
    link=f'https://kaoweilai.cn/zhenti-{y}-{kind}.html'
    with u.urlopen(link,timeout=18) as r:page=r.read().decode('utf8')
    marks=list(re.finditer(r'<div class="q" id="q(\d+)" data-t="逻辑判断">',page))
    active='';out=[]
    before=0
    for m in marks:
        i=int(m[1]);name=f'{y}-{kind}-{i}'
        gap=page[before:m.start()]
        if '<div class="mt">材料</div>' in gap and before>0:
            chunk=gap.split('<div class="mt">材料</div>')[-1]
            assert '<img' not in chunk
            active=clean(chunk);assert len(active)>45
        before=page.index('</details>',m.start())
        block=page[m.start():page.index('<details>',m.start())]
        if '<img' in block:print('skip image',name);continue
        lines=clean(block.split('<div class="qb">')[1].split('<ol')[0])
        opts=re.findall('<li><span>([ABCD])</span><div>(.*?)</div></li>',block,re.S)
        ans=re.search('参考答案：([ABCD])',page[m.start():before])
        if not ans or ''.join(x for x,_ in opts)!='ABCD':print('skip invalid',name);continue
        if active:text,question=active,lines
        else:
            cut=max(lines.rfind(c,0,len(lines)-1) for c in '。？！')+1
            text,question=lines[:cut],lines[cut:]
        if not text or not question:print('skip missing',name);continue
        out.append(dict(example_id=name,text=text,question=question,options=[clean(t) for _,t in opts],
                        answer='ABCD'.index(ans[1]),source=link+f'#q{i}',shared=bool(active)))
    print(y,kind,len(out),sum(e['shared'] for e in out),flush=True)
    return out

def norm(s):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s)).lower()
def signature(e):return norm(e['text']+e['question'])+'|'+''.join(sorted(norm(o) for o in e['options']))
def simset(e):
    s=signature(e)
    return {s[i:i+5] for i in range(len(s)-4)}
def main():
    orig=json.loads((DATA/'external.json').read_text(encoding='utf8'))
    sources={(y,k) for y in range(2022,2027) for k in ['ds','fs','zf'] if k!='ds' or y==2022}
    seen={signature(e):e for e in orig};dups=[];extra=[];overlap=[]
    train,dev,test=load()
    prior=set(map(key,train+dev+test))
    for y,k in sorted(sources):
        for t in range(2):
            try:rows=parse(y,k);break
            except Exception as exc:
                if t:raise
                print('retry',y,k,str(exc));time.sleep(2)
        for e in rows:
            sig=signature(e)
            if sig in seen:
                prev=seen[sig]
                assert norm(e['options'][e['answer']])==norm(prev['options'][prev['answer']])
                dups.append(e['example_id']);continue
            if key(e) in prior:
                overlap.append(e['example_id']);continue
            seen[sig]=e
            extra.append(e)
        time.sleep(.3)
    # Additional plausible near-duplicates are logged for inspection, not selected using model predictions.
    pairs=[]
    for i,e in enumerate(extra):
        a=simset(e)
        for prev in orig+extra[:i]:
            b=simset(prev)
            j=len(a&b)/len(a|b)
            if j>.62:pairs.append([e['example_id'],prev['example_id'],round(j,4)])
    print('unique additional',len(extra),'duplicate',len(dups),'seen',len(overlap),'similar',len(pairs))
    (DATA/'extra.json').write_text(json.dumps(extra,ensure_ascii=False,indent=1),encoding='utf8')
    (ROOT/'national_manifest.json').write_text(json.dumps(dict(duplicates=dups,overlap=overlap,similar=pairs,
        unique=[dict(id=e['example_id'],source=e['source'],hash=hashlib.sha256(signature(e).encode()).hexdigest()) for e in extra]),indent=2),encoding='utf8')
if __name__=='__main__':main()
