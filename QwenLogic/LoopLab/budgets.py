"""Read K=1..4 endpoints, never treat an intermediate state as a smaller K endpoint."""
from inner import *
@torch.no_grad()
def prefix_scores(net,ds,tok,rows):
    seq=prepare(rows,tok)
    bounds=torch.tensor([s[1] for s in seq],device='cuda')
    f=torch.empty(len(rows),2049,device='cuda')
    z=torch.empty(len(rows),4,4,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x,end,ix in ds[0]:
            h,pe,pos=net.prefix(x)
            stem=(pos<=bounds[ix,1:2]).float()
            context=(stem[:,:,None]*h.float()).sum(1)/stem.sum(1,keepdim=True)
            options=h[torch.arange(len(ix),device='cuda')[:,None],bounds[ix,2:6]].float().mean(1)
            f[ix]=torch.cat([context,options,(end.float()+1).log()[:,None]],dim=1)
            for k in range(1,5):
                z[ix,k-1]=net.run_budget(h,pe,pos,end,k)
    return z,f.cpu().numpy()

def controller(devfeat,devz,y,seed):
    # Entirely dev-fitted predictor. Budget is selected before entering the loop.
    mean=devfeat.mean(0);sd=devfeat.std(0).clip(min=1e-4)
    x=(devfeat-mean)/sd
    _,_,basis=np.linalg.svd(x,full_matrices=False)
    basis=basis[:64].T
    scale=(x@basis).std(0).clip(min=1e-4)
    proj=basis/scale
    mat=np.column_stack([x@proj,np.ones(len(x))])
    tgt=(devz.argmax(-1)==y[:,None]).cpu().numpy()
    penalty=np.diag([20.]*64+[1e-5])
    W=np.zeros((65,4))
    for k in range(4):
        for _ in range(18):
            p=1/(1+np.exp(-(mat@W[:,k]).clip(-30,30)))
            grad=mat.T@(p-tgt[:,k])+penalty@W[:,k]
            hess=(mat.T*(p*(1-p)))@mat+penalty
            W[:,k]-=np.linalg.solve(hess,grad)
            if abs(grad).max()<1e-7:break
    np.savez_compressed(OUT/f'policy-{seed}.npz',mean=mean,sd=sd,proj=proj,W=W)
    return lambda f: np.column_stack([((f-mean)/sd)@proj,np.ones(len(f))])@W
@torch.no_grad()
def evaluate(kind,seed,tok,net,raw):
    name=f'{kind}-{seed}'
    cfg=get(OUT/(name+'.json'))
    state=torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu',mmap=True)
    net.load_state_dict(state,strict=True);del state
    net.eval()
    depths=[1,2,3,4] if kind=='damp' else [1]
    for key in EVAL:
        data=raw[key]
        ds=batches(data,tok)
        t0=time.perf_counter()
        if kind=='damp':
            z,features=prefix_scores(net,ds,tok,data)
            if key=='dev':choose=controller(features,z,ds[1],seed)
            predicted=choose(features)
            assert np.isfinite(predicted).all()
            (OUT/name).mkdir(exist_ok=True)
            np.save(OUT/name/f'{key}_decision.npy',predicted,allow_pickle=False)
        else:
            z=predict(net,ds,depths)
        if key=='dev':
            q=score(z[:,-1],ds[1])
            assert cfg['history'][cfg['chosen']-1]['dev']['correct']==q['correct'],(name,q)
            info=[score(v,ds[1])['pct'] for v in z.unbind(dim=1)]
            print(name,'dev',info,flush=True)
            if kind=='damp':
                other=predict(net,ds,[4],False)
                print('no damping (dev)',score(other[:,0],ds[1]),flush=True)
                store_scores(OUT/(name+'-undamped'),key,data,other)
            if kind=='one':
                other=predict(net,ds,[4])
                print('no loop training (dev)',score(other[:,0],ds[1]),flush=True)
                store_scores(OUT/(name+'-untrained'),key,data,other)
        store_scores(OUT/name,key,data,z)
        print(name,key,'seconds',round(time.perf_counter()-t0,3),flush=True)
        del ds
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('--kinds',nargs='+',default=['one','damp'])
    args=parser.parse_args()
    init(args.seed)
    tok,lm=base()
    net=Damped(lm).eval().requires_grad_(False)
    raw=parts()
    for k in args.kinds:
        evaluate(k,args.seed,tok,net,raw)
    print('DONE budgets',args.seed)
