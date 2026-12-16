"""V3 parallel embeddings before the unchanged nine-token Qwen3 chat suffix."""
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from attention.decision import Decision, ARMS as DECISION
from attention.short_joint import ARMS as SHORT

SUFFIX = (151645,198,151644,77091,198,151667,271,151668,271)
INIT_STD = 0.029202167
PERIOD_ID = 13


def _spec(name, n):
    base = DECISION["B0"] if name in ("V3A","V3B") else SHORT["T1C"]
    return dict(base, n_tokens=n, token_rows=1 if name=="V3D4" else n,
                token_trainable=n>0 and name not in ("V3D1","V3D2"),
                token_init="none" if not n else "period" if name=="V3D1" else "I1")


ARMS = {name:_spec(name,n) for name,n in dict(
    V3A=0,V3B=8,V3C=0,V3D=8,V3D1=8,V3D2=8,V3D4=8,V3E4=4,V3E16=16).items()}


def starts(positions):
    # An option-final Unicode character can occupy multiple pieces in the tokenizer.
    return positions[:,-1]+1-len(SUFFIX)


def validate_batches(ds):
    """Check the template and row alignment once, before splitting into microbatches."""
    batches,gold,nt = ds
    suffix = torch.tensor(SUFFIX,device=gold.device)
    cols = torch.arange(len(SUFFIX),device=gold.device)
    valid,ids,ends = [],[],[]
    for x,pos,ix in batches:
        if pos.shape!=(len(x),7) or ix.shape!=(len(x),):
            raise ValueError("Expected seven endpoints and one index per row")
        p = starts(pos)
        where = p[:,None]+cols
        suffix_ids = x.gather(1,where.clamp(min=0,max=x.shape[1]-1))
        valid.append((suffix_ids==suffix).all(1) & (p>pos[:,5]) & (p>=1) & (pos[:,-1]<x.shape[1]))
        ids.append(ix)
        ends.append(pos[:,-1])
    if not valid or not torch.cat(valid).all().item():
        raise ValueError("Invalid chat suffix or insertion boundary")
    if (not torch.equal(torch.cat(ids).sort().values,torch.arange(len(gold),device=gold.device))
            or int((torch.cat(ends)+1).sum())!=nt or not ((gold>=0)&(gold<4)).all().item()):
        raise ValueError("Invalid sample axis, token count or labels")


def causal_mask(positions,width,n):
    """Explicit SDPA control. True keys are causal and unpadded, even for unused queries."""
    col = torch.arange(width+n,device=positions.device)
    return ((col[:,None]>=col[None,:])[None,None] &
            (col[None,None,None,:]<=(positions[:,-1]+n)[:,None,None,None]))


def initialize(weight,spec,seed):
    rows,width = spec["token_rows"],weight.shape[1]
    if spec["token_init"]=="period":
        return weight[PERIOD_ID].detach().float().expand(rows,-1).clone()
    if not rows:
        return weight.new_empty((0,width),dtype=torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Draw at least eight rows so the shared-vector control always takes D's first row.
    z = torch.randn((max(8,rows),width),generator=rng,dtype=torch.float32)*INIT_STD
    return z[:rows].clone().to(weight.device)


def splice(text,tokens,p):
    """Per-row insertion by a permutation of embeddings. No host sync or in-place writes."""
    batch,width,d = text.shape
    if tokens.ndim==2:
        tokens = tokens.unsqueeze(0)
    n = tokens.shape[1]
    if not n:
        return text
    full = torch.cat((text,tokens.to(text).expand(batch,n,d)),dim=1)
    t = torch.arange(width+n,device=text.device)[None,:]
    offset = t-p[:,None]
    order = torch.where(offset<0,t,torch.where(offset<n,width+offset,t-n))
    return full[torch.arange(batch,device=text.device)[:,None],order]


class LatentModel(Decision):
    def __init__(self,lm,arm,seed):
        spec = ARMS[arm]
        super().__init__(lm,"B0" if spec["single"] else "E0")
        self.arm,self.spec,self.n_tokens = arm,spec,spec["n_tokens"]
        z = initialize(lm.model.embed_tokens.weight,spec,seed)
        self.register_buffer("initial_tokens",z.clone())
        if spec["token_trainable"]:
            self.reasoning_tokens = nn.Parameter(z)
        else:
            self.register_buffer("reasoning_tokens",z)
        self.check_tied()

    def embeddings(self,x,positions,tokens=None):
        text = self.base.model.embed_tokens(x)
        z = self.reasoning_tokens if tokens is None else tokens
        if z.ndim not in (2,3) or z.shape[-1]!=text.shape[-1] or z.shape[-2] not in (self.n_tokens,self.spec["token_rows"]):
            raise ValueError("Incompatible replacement token matrix")
        if z.ndim==3 and z.shape[0] not in (1,len(x)):
            raise ValueError("Incompatible replacement batch")
        if z.shape[-2]!=self.n_tokens:
            z = z.expand(*z.shape[:-2],self.n_tokens,z.shape[-1])
        return splice(text,z,starts(positions))

    def forward(self,x,positions,k=1,*,tokens=None,mask=None,observer=None):
        """Observer receives (event, step, hidden). A supplied SDPA mask replaces causal in all layers."""
        if k not in self.spec["budgets"]:
            raise ValueError(f"Unsupported budget {k} for {self.arm}")
        h = self.embeddings(x,positions,tokens)
        core = self.base.model
        ends = positions[:,-1]+self.n_tokens
        pos = torch.arange(h.shape[1],device=h.device)[None]
        pe = core.rotary_emb(h,position_ids=pos)
        if mask is not None and (mask.dtype!=torch.bool or mask.shape!=(len(x),1,h.shape[1],h.shape[1])):
            raise ValueError("Expected a boolean [batch,1,expanded_width,expanded_width] mask")

        def block(state,start,stop):
            if mask is None:
                return self.segment(state,start,stop,pe,pos)
            for i in range(start,stop):
                state = core.layers[i](state,attention_mask=mask,position_embeddings=pe,position_ids=pos,use_cache=False)
            return state

        if observer is not None:
            observer("embed",0,h)
        h = block(h,0,6)
        if observer is not None:
            observer("prefix",0,h)
        for step in range(1,k+1):
            q = block(h,6,10)
            h = q if k==1 else torch.lerp(h.float(),q.float(),1./k).to(q.dtype)
            if observer is not None:
                observer("step",step,h)
        h = block(h,10,28)
        if observer is not None:
            observer("suffix",k,h)
        last = core.norm(h[torch.arange(len(x),device=x.device),ends])
        with torch.autocast(device_type=x.device.type,enabled=False):
            return last.float() @ self.base.lm_head.weight[32:36].float().T
