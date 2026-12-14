"""Read published fields without rewriting text or deriving any logical relations."""
from collections import Counter
from pathlib import Path
import json
import re
import unicodedata
import hashlib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
SPLITS = ('train', 'dev', 'test')


def raw(split):
    p = DATA / (split + '_zh.txt')
    rows = [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    assert all(len(r['options']) == 4 and r['answer'] in range(4) for r in rows)
    return rows


def key(row):
    # Only for duplicate detection. The model always receives the original string.
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC',row['text']).lower())


def fields(row):
    return [row['text'],row['question'],*row['options']]


def load():
    train,dev,test = (raw(s) for s in SPLITS)
    seen = {key(r) for r in test}
    dev = [r for r in dev if key(r) not in seen]
    seen.update(key(r) for r in dev)
    train = [r for r in train if key(r) not in seen]
    assert not (set(map(key, train)) & set(map(key,dev+test)))
    return [train,dev,test]


def vocabulary(train):
    return {ch:i+2 for i,ch in enumerate(sorted(set(''.join(t for r in train for t in fields(r)))))}


def encode(vocab, strings):
    return [[vocab.get(ch,1) for ch in s] for s in strings]


def subset(row):
    # Reporting only, never used to select training examples, features, or a model.
    return len(re.findall('如果|只有|只要|除非|假如|倘若|若|一旦|仅当',row['text'])) >= 2


def save(obj,path):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    rows = load()
    vocab = vocabulary(rows[0])
    save(vocab,OUT/'vocab.json')
    manifest = {'vocab_with_specials':len(vocab)+2}
    for s, part in zip(SPLITS,rows):
        counts = Counter(''.join(t for r in part for t in fields(r)))
        manifest[s] = dict(original=len(raw(s)),used=len(part),characters=counts.total(),
                       unseen=sum(n for c,n in counts.items() if c not in vocab),
                       repeated_conditions=sum(map(subset,part)),
                       empty_choice=sum(any(not t.strip() for t in r['options']) for r in part),
                       empty_question=sum(not r['question'].strip() for r in part),
                       key_hash=hashlib.sha256(json.dumps(part,ensure_ascii=False).encode()).hexdigest(),
                       answer_counts=dict(Counter(r['answer'] for r in part)))
    print(manifest)
    save(manifest,OUT/'data_report.json')
