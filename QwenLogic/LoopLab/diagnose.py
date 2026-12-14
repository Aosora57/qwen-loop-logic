"""Exploratory diagnostics. Does deeper computation change choices, or mostly confidence?"""
from analyze import *
def pct(x):return round(float(np.mean(x)*100),4)
def diagall():
    out={};seeds=[42,43,44]
    for split,rows in datasets().items():
        y=np.array([r['answer'] for r in rows])
        def load_many(name):
            return np.stack([load(f'{name}-{s}',split,rows) for s in seeds])
        signals={}
        for key,model in [('inner','damp'),('v1','aux-v14'),('res','aux-res4'),('pc','aux-pc4'),('belief','aux-belief4')]:
            logits=load_many(model)
            labels=logits.argmax(-1)
            hit=labels==y[None,:,None]
            first=hit[:,:,0];last=hit[:,:,-1]
            choices=(labels!=labels[:,:,:1]).any(2)
            p=probs(logits)
            diag=dict(any_changed=pct(choices),ever_correct=pct(hit.any(2)),choice_same=pct(labels[:,:,-1]==labels[:,:,0]),
                      rescued=pct(~first&last),harmed=pct(first&~last),
                      changed_count=choices.sum(1).tolist(),max_probability=p.max(-1).mean((0,1)).round(5).tolist(),
                      possible_gain_pp=pct(hit.any(2)&~first),errors_recovered=pct(last[~first]),
                      correct_lost=pct(~last[first]),accuracy=(hit.mean((0,1))*100).round(4).tolist())
            if key not in ('inner',):
                stats=np.stack([np.load(DIR/f'{model}-{s}'/f'{split}_states.npy',allow_pickle=False) for s in seeds])
                diag['update_rms']=stats[:,:,:,1].mean((0,1)).round(5).tolist()
                if key=='pc':
                    err=stats[:,:,:,0]
                    diag['evidence_mse']=err.mean((0,1)).round(5).tolist()
                    diag['mse_declines_pct']=pct(err[:,:,-1]<err[:,:,0])
                    diag['mse_change_by_transition']={}
                    for tag,cond in [('rescued',~first&last),('harmed',first&~last),('correct',first&last),('incorrect',~first&~last)]:
                        diff=(err[:,:,-1]-err[:,:,0])[cond]
                        diag['mse_change_by_transition'][tag]=dict(count=len(diff),mean=round(float(diff.mean()),5) if len(diff) else None)
                if key=='belief':diag['max_probability_shift']=stats[:,:,:,0].mean((0,1)).round(5).tolist()
            signals[key]=diag
        out[split]=signals
    (ROOT/'diagnostics.json').write_bytes(json.dumps(out,ensure_ascii=False,indent=1).encode())
if __name__=='__main__':diagall()
