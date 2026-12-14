"""Exploratory answer-conditioned refinement. No reference answer in the recurrence."""
from latent import Reader,torch,nn,F,math

class BeliefReader(Reader):
    def __init__(self):
        super().__init__('res')
        self.kind='belief'
        self.conflict=nn.Linear(self.width,self.width,bias=False)
        self.history_score=nn.Linear(self.width,1,bias=False)
        # Structural biases distinguish the newest and the previous slot.
        self.recency=nn.Parameter(torch.tensor([0.,-1.]))
        self.vote=nn.Sequential(nn.LayerNorm(self.width),nn.Linear(self.width,1))
        nn.init.constant_(self.vote[-1].bias,-.7)
    def forward(self,H,ends,pool,mask,prior,steps,ablate='normal'):
        X=((H.float()-self.center)/self.scale).clamp(-6,6).bfloat16()
        ev=self.proj(X)
        k,v=self.kv(ev).chunk(2,dim=-1)
        anchors=ev.gather(1,ends[:,:,None].expand(-1,-1,self.width))
        roles=torch.cat([self.roles[:,:1].expand(-1,4,-1),self.roles[:,1:]],1)
        s=self.anchor((anchors+pool@ev).float()*.5)+roles
        origin=(prior-prior.mean(-1,keepdim=True))*self.log_temp.exp()
        scores=origin
        hist=[s];outs=[];diagnostics=[]
        for t in range(steps):
            if t and ablate!='latest':
                recent=torch.stack(hist[-2:][::-1],dim=-1)
                similarities=self.history_score(self.anchor(recent.transpose(-2,-1))).squeeze(-1).float()
                w=(similarities+self.recency).softmax(-1)
                s=(recent*w[:,:,None]).sum(-1)
            old=s
            p=(origin if ablate=='open' else scores).softmax(-1)
            # Measure an option relative to its probability-weighted alternatives.
            opts=s[:,:4]
            mean=(opts*p[:,:,None]).sum(1,keepdim=True)
            contrast=(opts-mean)/(1.-p[:,:,None]).clamp_min(.2)
            msg=self.conflict(contrast)+self.inject((p-.25)[:,:,None])
            q_in=s+F.pad(msg,(0,0,0,4))
            u=s+self.drop(self.out(self.attn(self.query(q_in),k,v,mask)))
            qq,kk,vv=self.selfqkv(u).chunk(3,dim=-1)
            u=u+self.drop(self.selfout(self.attn(qq,kk,vv)))
            u=u+self.drop(self.ff(u))
            delta=(u-old).float()
            mag=delta.square().mean(-1,keepdim=True).add(1e-6).sqrt()
            s=old+delta*self.update(self.anchor(old)).float().sigmoid()/mag.clamp_min(1.)
            proposal=self.readout(torch.cat([s[:,:4],s[:,6:7].expand(-1,4,-1)],-1)).squeeze(-1).float()
            direction=proposal-proposal.mean(-1,keepdim=True)
            confidence=self.vote(s[:,:4]).float().squeeze(-1).sigmoid()
            predicted=scores+confidence*direction/math.sqrt(t+1)
            diagnostics.append(torch.stack([(predicted.softmax(-1)-p).abs().amax(1),(s-old).square().mean((1,2)).sqrt()],-1))
            outs.append(predicted);scores=predicted;hist.append(s)
        return torch.stack(outs,1),0.,torch.stack(diagnostics,1)
