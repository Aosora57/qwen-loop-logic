"""CPU sanity checks. Recalculate the published accuracy from independent CSV files."""
import csv, json, math
from pathlib import Path
from collections import Counter
HOME=Path(__file__).resolve().parent
def read(name):
    return json.loads((HOME/name).read_text(encoding='utf8'))
def rows(name):
    with (HOME/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    assert abs(a-b)<.00051,(a,b)
def sets(rs,k):
    return [row for row in rs if row['split'] in (['exam','extra'] if k=='national' else [k])]
def pred(z):
    return 'ABCD'[z.index(max(z))]
def independent_stop(trace,threshold):
    for j in range(1,4):
        z=trace[j]
        p=sorted([math.exp(score-max(z)) for score in z],reverse=True)
        if pred(z)==pred(trace[j-1]) and (p[0]-p[1])/sum(p)>=threshold:return j+1
    return 4
def run():
    scores=read('depth_summary.json')
    table=rows('answers.csv')
    assert len(table)==3*(1562+1594+93)
    for k in ('dev','test','exam','extra','national'):
        rr=sets(table,k)
        for key,v in scores[k]['models'].items():
            close(sum(t[key]==t['gold'] for t in rr)*100/len(rr),v['mean'])
    blob = None
    if (HOME/'lab.html').is_file():
        page=(HOME/'lab.html').read_text(encoding='utf8')
        blob=json.JSONDecoder().raw_decode(page.split('const dataset=',1)[1])[0]
        assert len(blob['items'])==93
    for mode,prefix in [('loops',''),('joint','joint_')]:
        ref=read(prefix+'exits.json')
        tt=rows(prefix+'trajectories.csv')
        assert len(tt)==len(table)
        for u,v in zip(table,tt):
            assert all(u[col]==v[col] for col in ('split','id','gold','seed'))
            assert v['r'+v['stop']]==v['stopped_answer']
            if not prefix:assert u['adaptive']==v['stopped_answer']
        for k in ('dev','test','exam','extra','national'):
            rr=sets(tt,k)
            for i,rate in enumerate(ref[k]['rounds_pct']):
                close(sum(t['r'+str(i+1)]==t['gold'] for t in rr)*100/len(rr),rate)
            a=ref[k]['policies']['stable_gap_screen']
            close(sum(t['stopped_answer']==t['gold'] for t in rr)*100/len(rr),a['pct'])
            close(sum(int(t['stop']) for t in rr)/len(rr),a['mean_steps'])
        if blob is None:
            print(mode, len(tt), 'CSV rows, round accuracies and exits OK (no local page)')
            continue
        opts=read(prefix+'rules.json')['policies']['stable_gap_screen']
        assert opts['threshold']==blob['threshold'][mode]
        for i,(u,v) in enumerate(zip(sets(table,'national'),sets(tt,'national'))):
            q=blob['items'][i//3]
            assert q['example_id']==v['id'] and 'ABCD'[q['answer']]==u['gold']
            assert pred(q['raw'])==u['original'] and pred(q['tuned'][i%3])==u['L28-r16']
            path=q[mode][i%3]
            assert [pred(x) for x in path]==[v[f'r{r}'] for r in range(1,9)]
            assert independent_stop(path,opts['threshold'])==int(v['stop'])
        print(mode, len(tt),'rows, round accuracies, 93 questions x 3 seeds, labels and exits OK')
    print('Base and matched controls checked.')
if __name__=='__main__':run()
