"""External, evaluation-only public exam sample. No question text is bundled for redistribution."""
from pathlib import Path
import html
import hashlib
import json
import re
import urllib.request
from corpus import DATA,OUT,save,load,key,fields

YEARS = (2023,2024,2025,2026)


def plain(markup):
    return html.unescape(re.sub(r'<[^>]+>', '', markup))


def parse(year):
    url=f'https://kaoweilai.cn/zhenti-{year}-ds.html'
    src=urllib.request.urlopen(url,timeout=30).read().decode('utf8')
    matches=list(re.finditer(r'<div class="q" id="q(\d+)" data-t="逻辑判断">',src))
    assert [int(m[1]) for m in matches]==list(range(101,111))
    para=src[matches[4].start():matches[5].start()]
    material=plain(para.split('<div class="mt">材料</div>')[1])
    assert len(material)>55
    out=[]
    for m in matches:
        q=int(m[1])
        block=src[m.start():src.index('<details>',m.start())]
        assert '<img' not in block
        prompt=plain(block.split('<div class="qb">')[1].split('<ol')[0])
        options=re.findall('<li><span>([ABCD])</span><div>(.*?)</div></li>',block,re.S)
        assert ''.join(x[0] for x in options)=='ABCD'
        opts=[plain(x[1]) for x in options]
        assert min(map(len,opts))>0
        answer=re.search('参考答案：([ABCD])',src[m.start():src.index('</details>',m.start())])[1]
        if q>=106:
            text,question=material,prompt
        else:
            # Last full stop before the final sentence. Exact text is preserved.
            cut=max(prompt.rfind(c,0,len(prompt)-1) for c in '。？！')+1
            text,question=prompt[:cut],prompt[cut:]
            assert text+question==prompt
        assert text and question
        out.append(dict(example_id=f'{year}-{q}',text=text,question=question,options=opts,
                        answer='ABCD'.index(answer),source=url+f'#q{q}',shared=q>=106))
    return out


def external():
    return json.loads((DATA/'external.json').read_text(encoding='utf8'))


def grams(s):
    return set(s[i:i+5] for i in range(len(s)-4))


if __name__=='__main__':
    from collections import Counter,defaultdict
    rows=[]
    for yr in YEARS:
        r=parse(yr)
        rows.extend(r)
        print(yr,[(len(x['text']),len(x['question'])) for x in r])
    train=load()[0]
    reverse=defaultdict(list)
    for i,r in enumerate(train):
        for g in grams(key(r)):
            reverse[g].append(i)
    match=[]
    for row in rows:
        g=grams(key(row))
        matches=Counter(i for word in g for i in reverse[word])
        ratio=max(matches.values(),default=0)/len(g)
        match.append(dict(item=row['example_id'],url=row['source'],overlap=round(ratio,4),
                          sha256=hashlib.sha256(json.dumps(fields(row),ensure_ascii=False).encode()).hexdigest()))
    print('Largest character 5-gram coverage by a training passage:',max(x['overlap'] for x in match))
    assert not (set(map(key,train)) & set(map(key,rows)))
    save(rows,DATA/'external.json')
    save(match,OUT/'exam_sources.json')
