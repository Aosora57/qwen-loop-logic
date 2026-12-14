"""Exploratory check on the seed-42 single-pass checkpoint, not a RecurTrace reproduction.
Compare two equal-cost, untrained, three-layer reentry positions. No selection on the scores."""
from all_layers import Every,ids
from deep import *
import numpy as np
from policy import read,D
@torch.no_grad()
def compare(net,batches,meta,k):
    records={}
    results={}
    for window in (None,11,25):
        z=torch.empty_like(batches[2])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for tokens,ends,index in batches[0]:
                x=net.emb(tokens)
                pos=torch.arange(x.shape[1],device=x.device)[None]
                pe=net.pos(x,position_ids=pos)
                for idx,block in enumerate(net.layers):
                    if idx==window:residual=x
                    x=block(x,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
                    if window is not None and idx==window+2:
                        x=torch.lerp(residual,x,.35)
                        for rr in range(window,window+3):
                            x=net.layers[rr](x,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
                last=net.norm(x[torch.arange(len(x),device=x.device),ends])
                with torch.autocast('cuda',enabled=False):
                    z[index]=last.float()@net.answer.T
        label={None:'single',11:'middle_12_14',25:'end_26_28'}[window]
        if window is None:
            assert (z.cpu()-torch.tensor(meta['pred'][k])).abs().max()<.05
        results[label]=objective(z,batches[1])
        records[label]=z.cpu().tolist()
    print(k,{key:a['correct'] for key,a in results.items()},flush=True)
    return dict(results=results,scores=records)
if __name__=='__main__':
    torch.set_num_threads(4)
    tok,lm=base()
    model=Every(lm)
    restore(model,D/'L28-r16-s42.pt')
    model.eval()
    sets=data()
    meta=read(D/'L28-r16-s42.json')
    out={k:compare(model,ids(sets,k,tok),meta,k) for k in ('dev','exam','extra')}
    (HERE/'position_check.json').write_text(json.dumps(out))
