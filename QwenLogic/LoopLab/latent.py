"""An evidence reader with 8 recurrent slots and a 256-dimensional shared state."""
from common import *
from features import scratch

def loadset(seed,key,rows):
    item=torch.load(scratch()/f's{seed}-{key}.pt',weights_only=True,map_location='cpu',mmap=True)
    assert item['ids']==[str(r['example_id']) for r in rows]
    lens=item['lengths']
    # Batches are sorted by prompt length. The batch order, not the examples within it, is shuffled.
    groups=[];ix=[]
    for i in sorted(range(len(lens)),key=lens.__getitem__):
        if ix and ((len(ix)+1)*lens[i]>28500 or len(ix)>=128):
            groups.append(ix);ix=[]
        ix.append(i)
    if ix:groups.append(ix)
    flat=item['h'].cuda()
    labels=torch.tensor([r['answer'] for r in rows],device='cuda')
    z=item['z'].cuda()
    offsets=torch.tensor([0]+lens,device='cuda').cumsum(0)[:-1]
    bounds=item['bounds'].cuda()
    assert all(lens[i]==int(v)+1 for i,v in enumerate(item['bounds'][:,-1]))
    batches=[]
    for inds in groups:
        ids=torch.tensor(inds,device='cuda')
        n=lens[inds[-1]]; j=torch.arange(n,device='cuda')
        pos=bounds[ids]
        valid=j[None,:]<=pos[:,6:7]
        loc=(offsets[ids,None]+j).masked_fill(~valid,0)
        # Segment types follow prompt formatter offsets, with no semantic annotations.
        segs=(j[None,None,:]>pos[:,:,None]).sum(1)
        ends=pos[:,[2,3,4,5,0,1,6,6]]
        slots=torch.tensor([2,3,4,5,0,1,6,7],device='cuda')
        pick=((slots[None,:,None]==segs[:,None,:])|(slots[None,:,None]==7))&valid[:,None]
        counts=pick.sum(2,keepdim=True)
        select=pick.float()/counts.clamp_min(1)
        # Handles a missing standalone question field without creating NaNs.
        select=torch.where(counts>0,select,F.one_hot(ends,n).float())
        boost=pick.float()*1.5
        boost[:,-1]=0
        mask=boost.masked_fill(~valid[:,None],float('-inf')).bfloat16()
        batches.append((ids,loc,ends,select.bfloat16(),mask[:,None]))
    return dict(h=flat,batches=batches,y=labels,z=z)

class Reader(nn.Module):
    def __init__(self,kind,width=256,d=96,heads=4):
        super().__init__()
        self.kind=kind
        self.h=heads
        self.width=width
        self.register_buffer('center',torch.zeros(1024))
        self.register_buffer('scale',torch.ones(1024))
        generator=torch.Generator().manual_seed(7109)
        self.register_buffer('basis',torch.linalg.qr(torch.randn(1024,d,generator=generator),mode='reduced').Q)
        self.proj=nn.Sequential(nn.Linear(1024,width,bias=False),nn.LayerNorm(width))
        self.kv=nn.Linear(width,2*width,bias=False)
        self.query=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width,bias=False))
        self.out=nn.Linear(width,width,bias=False)
        self.selfqkv=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*width,bias=False))
        self.selfout=nn.Linear(width,width,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*width),nn.GELU(),nn.Linear(3*width,width))
        self.roles=nn.Parameter(.2*torch.randn(1,5,width))
        self.anchor=nn.LayerNorm(width)
        self.drop=nn.Dropout(.10)
        self.readout=nn.Sequential(nn.LayerNorm(2*width),nn.Linear(2*width,width),nn.SiLU(),
                                     nn.Dropout(.10),nn.Linear(width,1,bias=False))
        if kind!='v1':
            self.inject=nn.Linear(1,width,bias=False)
            self.log_temp=nn.Parameter(torch.tensor(math.log(.4)))
        if kind=='pc':
            self.pred=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,d))
            self.feedback=nn.Linear(d,width,bias=False)
            self.gate=nn.Linear(width,1)
            nn.init.constant_(self.gate.bias,-1.5)
        self.update=nn.Linear(width,1)
        nn.init.constant_(self.update.bias,.5)
    @torch.no_grad()
    def condition(self,h):
        # Statistics computed strictly on the head's training inputs.
        sample=h[::max(1,len(h)//40960)][:40960].float()
        self.center.copy_(sample.mean(0))
        self.scale.copy_(sample.std(0).clamp_min(.05))
    def heads(self,x):
        return x.view(x.shape[0],x.shape[1],self.h,-1).transpose(1,2)
    def attn(self,q,k,v,mask=None):
        out=F.scaled_dot_product_attention(self.heads(q),self.heads(k),self.heads(v),attn_mask=mask)
        return out.transpose(1,2).flatten(2)
    def forward(self,H,ends,pool,mask,prior,steps,ablate='normal'):
        # H contains the full sequence, with right pads excluded from all reads.
        X=((H.float()-self.center)/self.scale).clamp(-6,6).bfloat16()
        evidence=self.proj(X)
        k,v=self.kv(evidence).chunk(2,dim=-1)
        anchors=evidence.gather(1,ends[:,:,None].expand(-1,-1,self.width))
        region=pool@evidence
        roles=torch.cat([self.roles[:,:1].expand(-1,4,-1),self.roles[:,1:]],1)
        s=self.anchor((anchors+region).float()*.5)+roles
        original=prior-prior.mean(-1,keepdim=True)
        if self.kind!='v1':
            scaled=original*self.log_temp.exp()
            s=s+self.inject(F.pad((scaled*.5).tanh(),(0,4))[:,:,None])
        if self.kind=='pc':
            # Fixed random sketches of frozen span means. This feature loss is not a masked task.
            target=F.layer_norm(((pool@X)@self.basis).float(),(self.basis.size(1),)).detach()
        outputs=[];aux=[];stats=[]
        for t in range(steps):
            old=s
            u=s+self.drop(self.out(self.attn(self.query(s),k,v,mask)))
            q0,k0,v0=self.selfqkv(u).chunk(3,dim=-1)
            u=u+self.drop(self.selfout(self.attn(q0,k0,v0)))
            u=u+self.drop(self.ff(u))
            err=u.new_zeros(u.shape[0])
            if self.kind=='pc':
                diff=target-self.pred(u).float()
                err=diff.square().mean((1,2))
                aux.append(err.mean())
                if ablate=='zero': diff=diff*0
                if ablate=='rotate':diff=diff.roll(1,dims=1)
                u=u+self.gate(self.anchor(u)).sigmoid()*self.feedback(diff)
            # Clip large residuals, then give subsequent reads a smaller update budget.
            delta=(u-old).float()
            size=delta.square().mean(-1,keepdim=True).add(1e-6).sqrt()
            step=self.update(self.anchor(old)).float().sigmoid()/math.sqrt(t+1)
            s=old+delta*step/size.clamp_min(1.)
            c=s[:,:4];global_view=s[:,6:7].expand(-1,4,-1)
            z=self.readout(torch.cat((c,global_view),dim=-1)).squeeze(-1).float()
            if self.kind!='v1':z=z+scaled
            outputs.append(z)
            stats.append(torch.stack([err,(s-old).square().mean((1,2)).sqrt()],-1))
        return torch.stack(outputs,1),sum(aux)/steps,torch.stack(stats,1)

def use(net,data,b,steps,ablate='normal'):
    ids,loc,ends,pool,mask=b
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net(data['h'][loc],ends,pool,mask,data['z'][ids],steps,ablate)

@torch.no_grad()
def evaluate(net,ds,steps,ablate='normal'):
    net.eval()
    n=len(ds['y'])
    z=torch.empty((n,steps,4),device='cuda')
    stats=torch.empty((n,steps,2),device='cuda')
    for b in ds['batches']:
        z[b[0]],_,stats[b[0]]=use(net,ds,b,steps,ablate)
    return z,stats
