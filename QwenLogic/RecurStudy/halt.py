"""Offline training only. The learned gate uses h_t and optional predicted-evidence errors, never decoder logits."""
import numpy as np
from core import *
from evaluate import splitdata
PROBES=(0,1,3,5)
def nll(z,y):
    return np.logaddexp.reduce(z.astype(float),-1)-np.take_along_axis(z,y[:,None,None],axis=2)[:,:,0]
def labels(z,y):
    loss=nll(z,y)
    after=np.minimum.accumulate(loss[:,::-1],1)[:,::-1]
    return (after[:,1:]<loss[:,:-1]-.01).astype(np.float32)
def tensor(x):return torch.from_numpy(x.astype(np.float32))
def pcrecon(f):
    # 512 trajectories reserved for this ridge fit. No answer labels used.
    g=torch.Generator().manual_seed(300)
    P=torch.linalg.qr(torch.randn(1024,96,generator=g),mode='reduced').Q
    h=tensor(f['state'][:512]);target=tensor(f['evidence'][:512])
    x=(h@P).reshape(-1,96)*32.
    xb=torch.cat([x,torch.ones_like(x[:,:1])],1)
    y=(target@P).repeat_interleave(h.size(1),0)*32.
    W=torch.linalg.solve(xb.T@xb+5.*torch.eye(xb.size(1)),xb.T@y)
    return P,W
def pcerror(h,e,P,W):
    x=h@P*32.
    err=(torch.cat([x,torch.ones_like(x[...,:1])],-1)@W-(e@P*32.)[:,None]).square().mean(-1).sqrt()
    delta=err-torch.cat([err[:,:1],err[:,:-1]],1)
    return torch.stack([err,delta],-1)
def feat(h,e,P,W,pc):
    extra=pcerror(h,e,P,W) if pc else h.new_zeros((*h.shape[:2],2))
    return torch.cat([h,extra],-1)
def fit(tr,pc):
    torch.manual_seed(408)
    P,W=pcrecon(tr)
    h=tensor(tr['state'][512:]);e=tensor(tr['evidence'][512:])
    y=tensor(labels(tr['logits'][512:],tr['gold'][512:])[:,PROBES]).reshape(-1)
    x=feat(h,e,P,W,pc)[:,PROBES].reshape(len(y),-1)
    mu=x.mean(0);std=x.std(0).clamp_min(1e-5)
    x=(x-mu)/std
    head=nn.Linear(x.shape[1],1);nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.02)
    total=200
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1.,(i+1)/12)*(.5+.5*math.cos(math.pi*max(0,i-12)/(total-12))))
    for j in range(total):
        ix=torch.randint(len(y),(128,))
        loss=F.binary_cross_entropy_with_logits(head(x[ix])[:,0],y[ix])
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        opt.step();sch.step()
    return dict(W=W,P=P,mu=mu,std=std,weight=head.weight.detach()[0],bias=head.bias.detach()[0],pc=pc,rate=float(y.mean()))
def gate(h,e,g):
    x=feat(h,e,g['P'],g['W'],g['pc'])
    return (((x-g['mu'])/g['std'])@g['weight']+g['bias']).sigmoid()
def signal(record,g):
    return gate(tensor(record['state']),tensor(record['evidence']),g).numpy()
def choose(p,floor,cut):
    stop=p<cut
    stop[:,:floor-1]=False;stop[:,-1]=True
    return stop.argmax(-1)
def select(rec,p,floor,best):
    y=rec['gold'];z=rec['logits'];ix=np.arange(len(y));hits=z.argmax(-1)==y[:,None];ce=nll(z,y)
    target=hits[:,best].mean()-.005;loss=ce[:,best].mean()+.01
    valid=[]
    for cut in np.linspace(0,1,101):
        d=choose(p,floor,float(cut))
        a=hits[ix,d].mean();v=ce[ix,d].mean()
        if a+1e-10>=target and v<=loss+1e-10:valid.append((float(d.mean()+1),float(v),float(-a),float(cut)))
    if valid:
        cost,l,b,c=min(valid)
        return dict(floor=floor,cut=c,dev_steps=cost,dev_nll=l,dev_accuracy=-b,fallback=None)
    return dict(floor=floor,cut=None,dev_steps=best+1,dev_nll=float(ce[:,best].mean()),dev_accuracy=float(hits[:,best].mean()),fallback=best+1)
def apply(p,rule):
    if rule['fallback'] is not None:return np.full(len(p),rule['fallback']-1,dtype=int)
    return choose(p,rule['floor'],rule['cut'])
def unpack(path):
    with np.load(path,allow_pickle=False) as ar:return {k:ar[k] for k in ar.files}
def small(path):
    with np.load(path,allow_pickle=False) as ar:return {k:ar[k] for k in ('logits','ids','gold')}
def fitgate(method,seed):
    folder=OUT/f'{method}-s{seed}-main'
    tr=unpack(folder/'gatefit.npz')
    dev=unpack(folder/'dev.npz')
    best=int((dev['logits'].argmax(-1)==dev['gold'][:,None]).mean(0).argmax())
    cfg=dict(fixed=best+1,rules={})
    for name in ['linear','pc']:
        g=fit(tr,name=='pc')
        torch.save(g,folder/(name+'.pt'))
        devp=signal(dev,g)
        for floor in (1,2):
            cfg['rules'][name+str(floor)]={**select(dev,devp,floor,best),'train_continue_rate':g['rate']}
        for f in folder.glob('*.npz'):
            if f.name=='gatefit.npz':continue
            p=signal(unpack(f),g)
            np.save(folder/(name+'-'+f.stem+'.npy'),p,allow_pickle=False)
    print(method,seed,'dev gate',[(k,round(v['dev_steps'],3),v['cut'],v['fallback']) for k,v in cfg['rules'].items()])
    put(folder/'rules.json',cfg)
if __name__=='__main__':
    import argparse
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='+');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    for name in a.methods:fitgate(name,a.seed)
