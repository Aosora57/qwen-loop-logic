"""Compare joint training with equal-rank single-pass LoRA AND its own first exit."""
from policy import *
def compare():
    torch.set_num_threads(2)
    parts=pieces()
    tr={k:read_traj(k,SEEDS,'joint') for k in parts}
    normal={k:np.stack([read(D/f'L28-r16-s{s}.json')['pred'][k] for s in SEEDS]) for k in parts}
    cfg=search(tr['dev'],parts['dev'])
    put('joint_rules.json',cfg)
    trace_records(parts,tr,cfg,SEEDS,'joint_trajectories.csv')
    parts['national']=parts['exam']+parts['extra']
    for z in tr,normal:z['national']=np.concatenate((z['exam'],z['extra']),axis=1)
    out={}
    print(cfg['dev_fixed'],cfg['policies']['stable_gap_screen'])
    for k,items in parts.items():
        x=tr[k]
        target=truth(items)
        metrics=analyze(x,items,cfg,3)
        base=normal[k].argmax(-1)==target
        ep=choose(signals(x[:,:,:4])['stable_gap'],cfg['policies']['stable_gap_screen']['threshold'])
        hits=x.argmax(-1)==target[None,:,None]
        preds={'joint1':hits[:,:,0],'joint2':hits[:,:,1],'joint3':hits[:,:,2],'joint4':hits[:,:,3],
               'dev_fixed':hits[:,:,cfg['dev_fixed']-1],'adaptive':collect(hits,ep)}
        metrics['single_pct']=percent(base)
        metrics['vs_single']={a:paired(v.mean(0)-base.mean(0),keys(items)) for a,v in preds.items()}
        metrics['adaptive_vs_first']=paired(preds['adaptive'].mean(0)-preds['joint1'].mean(0),keys(items))
        metrics['stable_wrong4_pct']=percent((x[:,:,:4].argmax(-1)==x[:,:,:1].argmax(-1)).all(-1)&(~hits[:,:,0]))
        print(k,metrics['rounds_pct'],metrics['policies']['stable_gap_screen'],metrics['vs_single']['adaptive'])
        out[k]=metrics
    put('joint_exits.json',out)
if __name__=='__main__':compare()
