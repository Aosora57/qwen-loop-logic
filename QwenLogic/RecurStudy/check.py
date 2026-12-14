"""CPU-only checks for the published experiment, standard library only."""
import csv, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
from gpu_policy import choose

ROOT = Path(__file__).resolve().parent
DEPTHS = [f'R{i}' for i in range(1, 9)]
SIZES = dict(dev=1562, test=1594, national=93, ceval=97, mtr=1536)
POLICIES = ('fixed', 'linear1', 'pc1')

def verify(condition, message):
    if not condition:
        raise ValueError(message)

def verify_mask():
    rows = [(i, f"GPU-mock{i}", i+3) for i in range(8)]
    for mask, expected in [(None,6), ('2',2), ('GPU-mock6',6), ('2,6',6), ('GPU-mock2',2)]:
        verify(choose(mask,rows)[0] == expected, mask)
    for mask in ['0','1','3','4','5','7','2,3','GPU-mock1','', '-1','GPU-unknown']:
        try:
            choose(mask, rows)
        except RuntimeError:
            continue
        raise ValueError(f'unexpected GPU accepted {mask}')

def verify_manifest(name, skip_missing):
    n = 0
    for ln in (ROOT/name).read_text('utf8').splitlines():
        sha, rel = ln.split('  ', 1)
        path = ROOT/rel
        if skip_missing and not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1<<20), b''):
                digest.update(block)
        verify(digest.hexdigest() == sha, f'SHA-256 {rel}')
        n += 1
    return n

def verify_raw(seed,k,m,data,pack):
    import numpy as np
    parent=ROOT/'runs'/f'{m}-s{seed}-main'
    parts=['exam','extra'] if k=='national' else [k]
    context=f'{seed} {k} {m}'
    start=0
    rules=(parent/'rules.json')
    settings=json.loads(rules.read_text('utf8')) if rules.exists() else None
    for part in parts:
        with np.load(parent/(part+'.npz'),allow_pickle=False) as arr:
            logits,ids,gold=arr['logits'],arr['ids'],arr['gold']
        pred=logits.argmax(-1)
        end=start+len(ids)
        rows=data[start:end]
        verify([r['id'] for r in rows]==ids.tolist(),context+' ids')
        verify([r['gold'] for r in rows]==['ABCD'[y] for y in gold],context+' gold')
        verify(np.isfinite(logits).all() and all(''.join('ABCD'[t] for t in p)==''.join(r[c] for c in DEPTHS) for p,r in zip(pred,rows)),context+' logits')
        if settings:
            verify(all(int(r['fixed_depth'])==settings['fixed'] for r in rows),context+' fixed')
            for name in ['linear','pc']:
                probs=np.load(parent/f'{name}-{part}.npy',allow_pickle=False)
                gate=settings['rules'][name+'1']
                if gate['fallback'] is not None:
                    selected=[gate['fallback']]*len(ids)
                else:
                    stop=probs<gate['cut']
                    stop[:,:gate['floor']-1]=False
                    stop[:,-1]=True
                    selected=(stop.argmax(1)+1).tolist()
                verify(selected==[int(r[name+'1_depth']) for r in rows],context+' gate '+name)
                if pack is not None and seed==42 and k!='dev':
                    verify(probs.tolist()==pack['groups'][k]['model'][m][name][start:end],context+' interactive gate')
        start=end
    verify(start==len(data),context+' rows')

def main():
    verify_mask()
    summary=json.loads((ROOT/'paired_summary.json').read_text('utf8'))
    pack = None
    if (ROOT/'dashboard.html').is_file():
        pack=json.JSONDecoder().raw_decode((ROOT/'dashboard.html').read_text('utf8').split('const pack=',1)[1])[0]
    expected={k:v for k,v in SIZES.items()}
    with (ROOT.parent/'LoopLab/data/eval_index.csv').open(encoding='utf-8', newline='') as fp:
        mtr = [dict(group=r['mtr_subset'],id=r['id']) for r in csv.DictReader(fp) if r['split']=='mtr']
    sub = {k:[i for i,row in enumerate(mtr) if row['group']==k] for k in ('logic','math','semantic')}
    for k,n in zip(sub,(1024,256,256)):
        verify(len(sub[k])==n, k)
        expected['mtr_'+k]=n
    total = 0
    for j,seed in enumerate(summary['seeds']):
        groups = defaultdict(list)
        detail=json.loads((ROOT/f'summary-{seed}.json').read_text('utf8'))['datasets']
        with (ROOT/f'predictions-{seed}.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                total += 1
                groups[r['dataset'],r['model']].append(r)
        models=set(detail['test']['models'])
        verify(set(groups)=={(k,m) for k in SIZES for m in models},f'splits {seed}')
        verify([r['id'] for r in groups['mtr','prior']]==[r['id'] for r in mtr], 'MTR subset order')
        for k,ix in sub.items():
            for m in models:
                groups['mtr_'+k,m]=[groups['mtr',m][i] for i in ix]
        for k,n in expected.items():
            ref = groups[k,'prior']
            rows = groups[k,'locked']
            gold = ''.join(r['gold'] for r in ref)
            ids = [r['id'] for r in ref]
            context=f'{seed} {k}'
            verify(len(rows)==len(ids)==n and set(gold)<=set('ABCD'),context)
            verify([r['R1'] for r in rows]==[r['R1'] for r in ref],context+' frozen control')
            tab = summary['datasets'][k]['results']
            for m in models:
                data=groups[k,m]
                if '--logits' in sys.argv and k in SIZES:
                    verify_raw(seed,k,m,data,pack)
                verify([(r['id'],r['gold']) for r in data]==list(zip(ids,gold)),context+' order '+m)
                detail_counts=detail[k]['models'][m]['n_correct']
                choices=[''.join(r[s] for s in DEPTHS) for r in data]
                verify(all(len(p)==len(detail_counts) and set(p)<=set('ABCD') for p in choices),context+' depth '+m)
                verify(detail_counts==[sum(p[t]==y for p,y in zip(choices,gold)) for t in range(len(detail_counts))],context+' hits '+m)
                if pack is not None and seed==42 and k!='dev':
                    g=pack['groups'][k]
                    verify(g['n']==n and g['gold']==gold and choices==g['model'][m]['pred'],context+' dashboard '+m)
            answers = {'single':[r['R1'] for r in ref], 'full':[r['R1'] for r in groups[k,'full']]}
            for c in DEPTHS:
                answers[c]=[r[c] for r in rows]
            for c in POLICIES:
                pred=[r[c+'_answer'] for r in rows]
                verify(pred==[r['R'+r[c+'_depth']] for r in rows],context+' selected depth '+c)
                answers[c]=pred
            for c,pred in answers.items():
                verify(sum(p==y for p,y in zip(pred,gold))==tab[c]['counts'][j],context+' '+c)
            for d in [4,8]:
                hits=sum(any(r[c]==r['gold'] for c in DEPTHS[:d]) for r in rows)
                verify(hits==tab['oracle'+str(d)]['counts'][j],context+' oracle')
            for c,rec in tab.items():
                verify(abs(rec['pct']-100*sum(rec['counts'])/(n*len(summary['seeds'])))<.000051,context+' mean '+c)
        print('OK',seed,len(models),'models;',len(expected),'groups')
    print('OK',total,'prediction rows; frozen first pass, exits, scores, GPU policy')
    if '--logits' in sys.argv:
        print('OK scores and halting probabilities from NPZ/NPY files')
    if '--sha' in sys.argv:
        print('OK file hashes',verify_manifest('STUDY.sha256', False),'weight hashes',verify_manifest('WEIGHTS.sha256','--all-weights' not in sys.argv))

if __name__=='__main__':
    main()
