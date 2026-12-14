"""Materialize the 28th block's full normalized residual stream. No answer keys in features."""
from common import *
import gc

def scratch():
    folder=Path(os.environ.get('LOOP_TEMP','/dev/shm'))/('looplab-'+str(os.getuid())+'-1214')
    folder.mkdir(mode=0o700,exist_ok=True)
    assert folder.stat().st_uid==os.getuid() and not folder.is_symlink()
    return folder

@torch.no_grad()
def encode(rows,tok,net,diagnostic=False):
    seq=prepare(rows,tok)
    lens=[len(s[0]) for s in seq]; groups=[]; ix=[]
    for i in sorted(range(len(rows)),key=lambda i:lens[i]):
        if (len(ix)+1)*lens[i]>9500 and ix:groups.append(ix);ix=[]
        ix.append(i)
    if ix:groups.append(ix)
    starts=np.array([0]+lens).cumsum()[:-1]
    if not diagnostic:
        hflat=torch.empty((sum(lens),1024),dtype=torch.bfloat16,device='cuda')
    z=torch.empty((len(rows),4),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for group in groups:
            n=max(lens[i] for i in group)
            x=torch.tensor([seq[i][0]+[0]*(n-lens[i]) for i in group],device='cuda')
            end=torch.tensor([lens[i]-1 for i in group],device='cuda')
            p=torch.tensor(group,device='cuda')
            h,pe,pos=net.pre(x)
            h=net.segment(h,11,28,pe,pos)
            loc=net.base.model.norm(h[torch.arange(len(group),device='cuda'),end])
            with torch.autocast('cuda',enabled=False):
                z[p]=loc.float()@net.base.lm_head.weight[32:36].float().T
            if not diagnostic:
                valid=pos<=end[:,None]
                dest=torch.as_tensor(starts[group],device='cuda')[:,None]+pos
                hflat.index_copy_(0,dest[valid],F.normalize(h[valid].float(),dim=-1).mul_(32.).bfloat16())
    d=dict(ids=[str(r['example_id']) for r in rows],lengths=lens,z=z.cpu(),
        bounds=torch.tensor([s[1] for s in seq],dtype=torch.long))
    assert torch.isfinite(z).all()
    if not diagnostic:
        assert torch.isfinite(hflat).all()
        d['h']=hflat.cpu()
    return d

def materialize(seed,sets,only_scores=()):
    init(seed)
    tok,net=setup('full',seed)
    folder=scratch()
    raw=parts()
    for key in sets:
        target=folder/f's{seed}-{key}.pt'
        out=OUT/f'full-{seed}'
        if target.exists() and (out/(('aux_train' if key=='aux' else key)+'.npz')).exists():
            print('reuse',key);continue
        t=time.perf_counter()
        rows=raw[key]; n0=len(get(HERE.parent/'data'/'external.json'))
        sub=[('exam',rows[:n0]),('extra',rows[n0:])] if key=='national' else [(key,rows)]
        pieces=[]
        for name,records in sub:
            d=encode(records,tok,net,key in only_scores)
            reference=HERE.parent/'RecurStudy'/'runs'/f'full-s{seed}-main'/(name+'.npz')
            if reference.exists():
                with np.load(reference,allow_pickle=False) as a:
                    assert a['ids'].tolist()==d['ids']
                    diff=float(np.abs(a['logits'][:,0]-d['z'].numpy()).max())
                    assert diff<.05 and np.array_equal(a['logits'][:,0].argmax(-1),d['z'].numpy().argmax(-1)),(name,diff)
            pieces.append(d)
        if len(pieces)>1:d={k:torch.cat([p[k] for p in pieces]) if torch.is_tensor(pieces[0][k]) else sum([p[k] for p in pieces],[]) for k in pieces[0]}
        if key not in only_scores:
            temp=target.with_suffix('.tmp')
            torch.save(d,temp);temp.replace(target)
        store_scores(out,key,rows,d['z'][:,None])
        log=score(d['z'],torch.tensor([r['answer'] for r in rows])) if key in ['dev','train','aux'] else 'held out'
        print(key,log,'tokens',sum(d['lengths']),'max',max(d['lengths']),'time',round(time.perf_counter()-t,1),flush=True)
        del d,pieces;gc.collect()
    print('DONE cache',seed)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('seed',type=int)
    a.add_argument('sets',nargs='+');a.add_argument('--scores-only',nargs='*',default=[])
    args=a.parse_args()
    materialize(args.seed,args.sets,args.scores_only)
