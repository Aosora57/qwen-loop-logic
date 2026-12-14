"""Frozen backbone experiments, matched independent single-reader baselines."""
from latent import *
import gc

def create(kind):
    if kind=='belief':
        from belief import BeliefReader
        return BeliefReader()
    return Reader(kind)

def fit(kind,steps,tr,dev,seed,split,epochs):
    name=f'{split}-{kind}{steps}-{seed}'
    torch.manual_seed(seed)
    net=create(kind).cuda()
    net.condition(tr['h'])
    count=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.045,fused=True)
    rng=random.Random(2301+seed)
    n=len(tr['batches'])*epochs
    warm=math.ceil(n*.075)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:(1+j)/warm if j<warm else .1+.45*(1+math.cos(math.pi*(j-warm)/(n-warm))))
    best=(-1,-1e9)
    cfg=dict(model=kind,steps=steps,split=split,seed=seed,epochs=epochs,updates=n,params=count,history=[])
    print('START',name,count,n,flush=True)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1,epochs+1):
        net.train()
        ids=list(range(len(tr['batches'])));rng.shuffle(ids)
        torch.cuda.synchronize();t0=time.perf_counter()
        trainloss=0
        for j in ids:
            b=tr['batches'][j]
            opt.zero_grad(set_to_none=True)
            logits,pc,_=use(net,tr,b,steps)
            y=tr['y'][b[0]]
            risks=loss(logits.flatten(0,1),y.repeat_interleave(steps)).view(-1,steps)
            target=.5*risks[:,-1].mean()+.5*risks.mean()+.05*pc
            target.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();sch.step()
            trainloss+=target.detach()*len(y)
        torch.cuda.synchronize()
        sec=time.perf_counter()-t0
        z,stats=evaluate(net,dev,steps)
        summary=[score(z[:,k],dev['y']) for k in range(steps)]
        m=summary[-1]; sel=(m['correct'],-m['nll'])
        if sel>best:
            best=sel;cfg['chosen']=ep;save_net(net,OUT/(name+'.pt'))
        cfg['history'].append(dict(epoch=ep,dev=summary,train_loss=float(trainloss)/len(tr['y']),seconds=round(sec,4),
                                peak=round(torch.cuda.max_memory_allocated()/2**30,3)))
        print(name,ep,[q['pct'] for q in summary],'nll',m['nll'],'s',round(sec,2),'GB',cfg['history'][-1]['peak'],flush=True)
    save(OUT/(name+'.json'),cfg)
    print('SELECT',name,cfg['chosen'],best,flush=True)

def fit_all(seed,split,grid,epochs):
    init(seed);p=parts()
    tr=loadset(seed,split,p[split]);dev=loadset(seed,'dev',p['dev'])
    print('base',score(tr['z'],tr['y']),score(dev['z'],dev['y']),flush=True)
    for setting in grid:
        fit(setting[:-1],int(setting[-1]),tr,dev,seed,split,epochs)
    print('DONE',seed,split,grid)

def restore(name):
    cfg=get(OUT/(name+'.json'))
    m=create(cfg['model'])
    m.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
    return m.cuda().eval(),cfg

def report_all(seed,names,sets):
    init(seed);p=parts()
    nets={name:restore(name) for name in names}
    for key in sets:
        data=loadset(seed,key,p[key])
        for name,(net,cfg) in nets.items():
            assert cfg['seed']==seed
            steps=cfg['steps']
            z,stats=evaluate(net,data,steps)
            if key=='dev':
                m=cfg['history'][cfg['chosen']-1]['dev']
                assert m[-1]['correct']==score(z[:,-1],data['y'])['correct']
                print(name,'dev', [v['pct'] for v in m])
            store_scores(OUT/name,key,p[key],z)
            np.save(OUT/name/f'{key}_states.npy',stats.cpu().numpy(),allow_pickle=False)
            if cfg['model'] in ('pc','belief') and steps==4:
                for mode in (['zero','rotate'] if cfg['model']=='pc' else ['open','latest']):
                    z,_=evaluate(net,data,steps,mode)
                    store_scores(OUT/(name+'-'+mode),key,p[key],z)
        del data;gc.collect()
        print('recorded',key,flush=True)
    print('DONE evaluate',seed,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['fit','score'])
    a.add_argument('seed',type=int);a.add_argument('--split',choices=['train','aux'],default='aux')
    a.add_argument('--grid',nargs='+',default=['v11','v14','res1','res4','pc1','pc4'])
    a.add_argument('--sets',nargs='+',default=EVAL)
    a.add_argument('--epochs',type=int,default=6)
    args=a.parse_args()
    if args.action=='fit':
        fit_all(args.seed,args.split,args.grid,args.epochs)
    else:
        report_all(args.seed,[f'{args.split}-{g}-{args.seed}' for g in args.grid],args.sets)
