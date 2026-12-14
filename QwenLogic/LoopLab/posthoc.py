"""Exploratory checks after the primary analysis: K=3, and a one-scalar control for calibration."""
from analyze import *
def temps(dev,y):
    # Temperature chosen solely by dev cross entropy. Strictly monotone for positive T.
    grid=np.geomspace(.25,10.,401)
    def obj(t):
        p=probs(dev/t)
        return -np.log(p[np.arange(len(y)),y].clip(min=1e-25)).mean()
    return float(min(grid,key=obj))
def build():
    data=datasets()
    seeds=(42,43,44)
    def many(model,k):
        return np.stack([load(f'{model}-{s}',k,data[k]) for s in seeds])
    devy=np.array([r['answer'] for r in data['dev']])
    out={'calibration':{},'third':{}}
    for name in ['full','one','damp','aux-pc4','aux-belief4']:
        v=many(name,'dev')[:,:,-1]
        ts=np.array([temps(z,devy) for z in v])
        entry=dict(temperature=ts.tolist())
        for k in ['test','fresh','national']:
            y=np.array([r['answer'] for r in data[k]])
            z=many(name,k)[:,:,-1]
            a=z/ts[:,None,None]
            assert np.array_equal(z.argmax(-1),a.argmax(-1))
            entry[k]=metrics(a,y)
        out['calibration'][name]=entry
    for k in ('test','fresh','national'):
        y=np.array([r['answer'] for r in data[k]])
        g=group_ids(data[k])
        a=many('damp',k).argmax(-1)==y[None,:,None]
        ref=many('one',k)[:,:,0].argmax(-1)==y[None]
        out['third'][k]=dict(vs_matched=paired(a[:,:,2],ref,g),vs_same=paired(a[:,:,2],a[:,:,0],g))
    (ROOT/'posthoc.json').write_bytes(json.dumps(out,indent=1).encode())
if __name__=='__main__':build()
