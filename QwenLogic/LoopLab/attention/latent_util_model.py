"""V4-1/2: matched latent/text pooling and direct four-way readouts."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as recompute, set_checkpoint_early_stop

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from attention.latent_token_model import LatentModel, ARMS as PREVIOUS, starts

ARMS = {}
for latent,text,kind in (("V41A","V41T","answer"),("V42A","V42T","mean_linear"),("V42B","V42U","last_lm")):
    for arm,origin,pool in ((latent,"V3D","latent"),(text,"V3C","text")):
        ARMS[arm] = dict(PREVIOUS[origin],pool_source=pool,readout=kind,aux_weight=.1 if kind=="answer" else 0.)


class UtilModel(LatentModel):
    def __init__(self,lm,arm,seed,checkpoint=False):
        spec = ARMS[arm]
        super().__init__(lm,"V3D" if spec["n_tokens"] else "V3C",seed)
        self.arm,self.spec,self.checkpoint = arm,spec,checkpoint
        self.classifier = None
        if spec["readout"]!="last_lm":
            # Identical initialization across matched comparisons, independent of backbone construction.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.classifier = nn.Linear(self.hidden_size,4,bias=True,dtype=torch.float32,device="cpu")
            self.classifier.to(lm.lm_head.weight.device)

    def pool(self,h,positions):
        end = starts(positions)+self.n_tokens
        cols = end[:,None]+torch.arange(-8,0,device=h.device)
        return h[torch.arange(len(h),device=h.device)[:,None],cols].float().mean(1)

    def segment(self,x,lo,hi,pe,pos):
        block = super().segment
        if not (self.checkpoint and self.training and torch.is_grad_enabled()):
            return block(x,lo,hi,pe,pos)
        # Whole two-layer segments are replayed, so added forward work has a known count.
        with set_checkpoint_early_stop(False):
            for i in range(lo,hi,2):
                x = recompute(block,x,i,min(i+2,hi),pe,pos,use_reentrant=False)
        return x

    def forward(self,x,positions,k=1,*,tokens=None,mask=None,observer=None,return_aux=False):
        if k not in self.spec["budgets"] or (return_aux and not self.spec["aux_weight"]):
            raise ValueError("Invalid budget or auxiliary readout")
        if mask is not None and (mask.dtype!=torch.bool or
                mask.shape!=(len(x),1,x.shape[1]+self.n_tokens,x.shape[1]+self.n_tokens)
                or (self.checkpoint and self.training)):
            raise ValueError("Masks are for uncheckpointed diagnostics")
        h = self.embeddings(x,positions,tokens)
        core = self.base.model
        pos = torch.arange(h.shape[1],device=x.device)[None]
        pe = core.rotary_emb(h,position_ids=pos)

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
        if return_aux:
            with torch.autocast(device_type=x.device.type,enabled=False):
                aux = self.classifier(self.pool(h,positions))
        h = block(h,10,28)
        if observer is not None:
            observer("suffix",k,h)
        kind = self.spec["readout"]
        if kind=="mean_linear":
            with torch.autocast(device_type=x.device.type,enabled=False):
                return self.classifier(core.norm(self.pool(h,positions)).float())
        end = positions[:,-1] if kind=="answer" else starts(positions)-1
        last = core.norm(h[torch.arange(len(x),device=x.device),end+self.n_tokens])
        with torch.autocast(device_type=x.device.type,enabled=False):
            logits = last.float() @ self.base.lm_head.weight[32:36].float().T
        return (logits,aux) if return_aux else logits
