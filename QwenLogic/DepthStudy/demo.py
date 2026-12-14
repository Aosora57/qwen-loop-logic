"""Build a local replay of all 93 public questions, using the stored model trajectories."""
import sys,json
from pathlib import Path
from policy import HERE,read,D,SEEDS,pieces,read_traj
def main():
    cfg=read(HERE/'rules.json')
    joint=read(HERE/'joint_rules.json')
    parts=pieces()
    results=[]
    for k in ('exam','extra'):
        raw=read(HERE.parent/'results'/f'choices-{k}.json')['views']['0123']['raw']
        tuned=[read(D/f'L28-r16-s{s}.json')['pred'][k] for s in SEEDS]
        logits=read_traj(k,SEEDS)
        joint_logits=read_traj(k,SEEDS,'joint')
        for i,e in enumerate(parts[k]):
            results.append(dict(**e,raw=raw[i],tuned=[v[i] for v in tuned],loops=logits[:,i].tolist(),joint=joint_logits[:,i].tolist()))
    assert len(results)==93
    template=(HERE/'lab.template.html').read_text(encoding='utf8')
    value=dict(items=results,threshold=dict(loops=cfg['policies']['stable_gap_screen']['threshold'],joint=joint['policies']['stable_gap_screen']['threshold']))
    encoded=json.dumps(value,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    (HERE/'lab.html').write_text(template.replace('__EXPERIMENT__',encoded),encoding='utf8')
if __name__=='__main__':main()
