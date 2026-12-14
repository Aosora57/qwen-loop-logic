"""From a CPU-only checkout, verify order, splits, paired controls, exits and aggregates."""
from analyze import *

def verify_source_data():
    old=ROOT.parent/'RecurStudy'
    source=read(ROOT/'data/source.json')
    lists=[]
    for k in ('fresh','aux'):
        f=ROOT/'data'/('aux_train.json' if k=='aux' else f'{k}.json')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==source[k]['sha256']
        x=read(f)
        assert len(x)==source[k]['n']
        lists.append(x)
    lists.extend([read(old/'external'/'mtr.json'),*corpus.load()])
    for i in range(2):
        keys=set(corpus.key(r) for r in lists[i])
        prev={corpus.key(r) for j,items in enumerate(lists) if j!=i for r in items}
        assert not keys&prev
        assert len(keys)==len(lists[i])
    ids=[{r['example_id'] for r in l} for l in lists[:3]]
    assert len(set.union(*ids))==sum(map(len,ids))
    print('OK extra splits and IDs')

def verify():
    old=ROOT.parent/'RecurStudy'
    if '--raw' in sys.argv:
        verify_source_data()
    else:
        print('Using text-free eval index. Use --raw with the original data for split overlap checks.')
    summary=read(ROOT/'summary.json')
    data=datasets()
    index = indexed_datasets()
    assert set(index) == set(data) == set(summary['datasets'])
    for name,rows in data.items():
        assert [(str(r['example_id']),r['answer']) for r in rows] == [
            (i['example_id'],i['answer']) for i in index[name]]
        groups = group_ids(rows)
        assert np.array_equal(groups, group_ids(index[name]))
        assert set(groups.tolist()) == set(range(summary['datasets'][name]['stems']))
    prev=read(old/'paired_summary.json')
    seq=summary['seeds']
    assert seq==[42,43,44]
    for seed in seq:
        a=read(DIR/f'one-{seed}.json');b=read(DIR/f'damp-{seed}.json')
        assert a['params']==b['params']==596049920
        assert a['updates']==b['updates']==801 and a['train_tokens']==b['train_tokens']
        assert a['max_initial_diff']==b['max_initial_diff']==0
        for head in ('pc','res','v1','belief'):
            u=read(DIR/f'aux-{head}1-{seed}.json');v=read(DIR/f'aux-{head}4-{seed}.json')
            assert u['params']==v['params'] and u['updates']==v['updates']
        assert calibration(seed,data['dev'])==summary['rules'][str(seed)]
    print('OK matched parameter counts, training schedules and stopping rules')
    with (ROOT/'predictions.csv').open(encoding='utf-8-sig') as f:
        flat=list(csv.DictReader(f))
    assert len(flat)==sum(map(len,data.values()))*len(seq)
    cursor=0
    for k,rows in data.items():
        ds=summary['datasets'][k]
        y=np.array([r['answer'] for r in rows])
        assert len(rows)==ds['n']
        for j,seed in enumerate(seq):
            printed=flat[cursor:cursor+len(rows)];cursor+=len(rows)
            z,cost,_=arm(seed,k,rows,summary['rules'][str(seed)])
            assert [(r['split'],r['id'],int(r['seed']),r['gold']) for r in printed]==[(k,str(r['example_id']),seed,'ABCD'[r['answer']]) for r in rows]
            for name,matrix in z.items():
                pred=matrix.argmax(-1)
                true=int((pred==y).sum())
                q=ds['metrics'].get(name,ds['seed42_only'].get(name))
                assert q['counts'][j]==true,(k,name,seed)
                if name in printed[0]:
                    assert [r[name] for r in printed]==['ABCD'[i] for i in pred],(k,name,seed)
                if name=='full' and k!='fresh':
                    assert true==prev['datasets'][k]['results']['full']['counts'][j]
            for name,ids in cost.items():
                assert ids.tolist()==[int(r[name+'_steps']) for r in printed]
            if k=='dev':
                for group,method in [('one','one'),('d4','damp')]:
                    tr=read(DIR/f'{method}-{seed}.json')
                    selected=max(tr['history'],key=lambda r:(r['dev']['correct'],-r['dev']['nll']))
                    assert selected['epoch']==tr['chosen'] and selected['dev']['correct']==int((z[group].argmax(-1)==y).sum())
                for head in ['res','pc','v1','belief']:
                    for depth in [1,4]:
                        tr=read(DIR/f'aux-{head}{depth}-{seed}.json')
                        chosen=max(tr['history'],key=lambda r:(r['dev'][-1]['correct'],-r['dev'][-1]['nll']))
                        assert chosen['epoch']==tr['chosen'] and chosen['dev'][-1]['correct']==int((z[f'{head}_{depth}'].argmax(-1)==y).sum())
        for name,val in ds['metrics'].items():
            assert abs(100*np.mean(val['counts'])/len(rows)-val['pct'])<.000051
        for pair,r in ds['paired'].items():
            a,b=pair.split('-')
            net=np.array(r['fixed'])-r['spoiled']
            assert np.array_equal(np.array(ds['metrics'][a]['counts'])-ds['metrics'][b]['counts'],net)
            assert abs(float(net.mean())*100/len(rows)-r['pp'])<.000051
            assert r['ci975'][0]<=r['ci95'][0]<=r['ci95'][1]<=r['ci975'][1]
        print('OK',k,len(rows))
    # The three-step comparison was added after the primary four-step test.
    study = read(ROOT/'posthoc.json')['third']
    for k,comparisons in study.items():
        rows = data[k]
        gold = np.asarray([r['answer'] for r in rows])
        def hits(model, step):
            return np.stack([load(f'{model}-{s}',k,rows)[:,step].argmax(-1)==gold for s in seq])
        for key,ref in [('vs_matched',hits('one',0)),('vs_same',hits('damp',0))]:
            measured = paired(hits('damp',2),ref,group_ids(rows))
            assert measured == comparisons[key], (k,key,measured)
    print('OK three-step paired intervals and',cursor,'rows in predictions.csv')
    if '--sha' in sys.argv:
        for filename in ['ARTIFACTS.sha256']+(['CHECKPOINTS.sha256'] if '--weights' in sys.argv else []):
            lines=(ROOT/filename).read_text('utf8').splitlines()
            for line in lines:
                sha,rel=line.split('  ',1)
                f=ROOT/rel
                h=hashlib.sha256()
                with f.open('rb') as fp:
                    for chunk in iter(lambda:fp.read(4194304),b''):
                        h.update(chunk)
                assert h.hexdigest()==sha,rel
            print('OK',filename,len(lines))
if __name__=='__main__':verify()
