"""Qwen3-0.6B, tied middle blocks 12..14 (one-based). No generation or answer-key input."""
import json,math,random,time,os,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
sys.path.insert(1,str(ROOT.parent/'DepthStudy'))
from extract import prepare,base as _load_chat,data
from gpu_policy import select as select_gpu
def base():
    select_gpu()
    return _load_chat()
from tail import Rank,objective
OUT=ROOT/'runs'
OUT.mkdir(exist_ok=True)
def put(f,obj):
    Path(f).write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
def get(f):
    return json.loads(Path(f).read_text(encoding='utf8'))
def batches(rows,tok,limit=9500):
    seq=prepare(rows,tok)
    y=torch.tensor([r.get('answer',-1) for r in rows],device='cuda')
    groups=[];ids=[]
    for i in sorted(range(len(rows)),key=lambda j:len(seq[j][0])):
        if ids and (len(ids)+1)*len(seq[i][0])>limit:groups.append(ids);ids=[]
        ids.append(i)
    if ids:groups.append(ids)
    items=[]
    for ix in groups:
        L=max(len(seq[b][0]) for b in ix)
        x=torch.tensor([seq[b][0]+[0]*(L-len(seq[b][0])) for b in ix],device='cuda')
        ends=torch.tensor([len(seq[b][0])-1 for b in ix],device='cuda')
        items.append((x,ends,torch.tensor(ix,device='cuda')))
    return items,y,sum(len(r[0]) for r in seq)
def rms(x):
    return F.rms_norm(x,(x.shape[-1],),eps=1e-6)

class Memory(nn.Module):
    """Positionwise multihead attention over previous visits to one layer, window of 3."""
    def __init__(self,d=1024):
        super().__init__()
        self.q=nn.Linear(d,512,bias=False)
        self.kv=nn.Linear(d,1024,bias=False)
        self.o=nn.Linear(512,d,bias=False)
        self.gate=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))
        nn.init.constant_(self.gate[-1].bias,-3.)
        self.gamma=nn.Parameter(torch.ones(()))
        self.beta=nn.Parameter(torch.tensor([.25,.0625,.015625,.00390625]))
    def forward(self,states):
        # states contain previous layer outputs, oldest to newest. Cache projected K/V as well.
        old=states[-1][0];q0=rms(old)
        b,l,d=old.shape
        q=rms(self.q(q0).view(b,l,4,128))
        kv=self.kv(q0).view(b,l,2,4,128)
        k,v=kv.unbind(2)
        states[-1]=(old,rms(k),v)
        ages=range(len(states),0,-1)
        if len(states)==1:
            z=v
            mean=q0
        else:
            dots=torch.stack([((q*key).sum(-1)*128**(-.5)).float()-age*self.beta for age,(_,key,_) in zip(ages,states)],-1)
            a=dots.softmax(-1).to(q.dtype)
            z=sum(a[...,i,None]*s[2] for i,s in enumerate(states))
            mean=rms(sum(s[0] for s in states)*(1/len(states)))
        g=self.gate(torch.cat([q0,mean],-1)).sigmoid()
        return (self.gamma*g*self.o(z.flatten(-2))).to(old.dtype)

class Mid(nn.Module):
    def __init__(self,lm,method,seed=42):
        super().__init__()
        self.method=method
        self.base=lm.requires_grad_(method.startswith('full'))
        self.has_loop=method not in ('single','full','raw')
        self.has_memory=method in ('lma','locked','full_lma','base_lma')
        if method in ('single','lma','plain','locked'):
            for layer in self.base.model.layers:
                for obj,name in ((layer.self_attn,'q_proj'),(layer.self_attn,'v_proj'),(layer.self_attn,'o_proj'),(layer.mlp,'down_proj')):
                    setattr(obj,name,Rank(getattr(obj,name),16))
        if method=='locked':
            self.load_single(seed)
            self.base.requires_grad_(False)
        if self.has_loop:self.alpha=nn.Parameter(torch.tensor(0.,device='cuda'))
        if self.has_memory:self.mem=nn.ModuleList([Memory() for _ in range(3)]).cuda()
    def load_single(self,seed):
        w=torch.load(ROOT.parent/'DepthStudy'/'depth'/f'L28-r16-s{seed}.pt',map_location='cpu',weights_only=True)
        upd={'model.'+k:v for k,v in w.items()}
        assert set(upd)=={n for n,p in self.base.named_parameters() if p.requires_grad}
        self.base.load_state_dict(upd,strict=False)
    def segment(self,x,lo,hi,pe,pos):
        for i in range(lo,hi):
            x=self.base.model.layers[i](x,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
        return x
    def pre(self,tokens):
        x=self.base.model.embed_tokens(tokens)
        pos=torch.arange(x.shape[1],device=x.device)[None]
        pe=self.base.model.rotary_emb(x,position_ids=pos)
        e=self.segment(x,0,11,pe,pos)
        return e,pe,pos
    def step(self,h,t,e,pe,pos,history,read=True,window=3):
        if t>1:h=h+self.alpha*rms(e)
        for i in range(3):
            if t>1 and self.has_memory and read:h=h+self.mem[i](history[i])
            h=self.segment(h,11+i,12+i,pe,pos)
            if self.has_memory and read:
                history[i].append((h,None,None))
                if len(history[i])>window:history[i].pop(0)
        return h
    def decode(self,h,ends,pe,pos):
        h=self.segment(h,14,28,pe,pos)
        h=self.base.model.norm(h[torch.arange(len(h),device=h.device),ends])
        with torch.autocast('cuda',enabled=False):
            return h.float()@self.base.lm_head.weight[32:36].float().T
    def forward(self,tokens,ends,steps=1,read=True,window=3):
        e,pe,pos=self.pre(tokens);h=e;memory=[[],[],[]]
        for t in range(1,steps+1):h=self.step(h,t,e,pe,pos,memory,read,window)
        return self.decode(h,ends,pe,pos)
def named_trainables(net):
    return {n:p for n,p in net.named_parameters() if p.requires_grad}
def load_net(net,path):
    w=torch.load(path,weights_only=True,map_location='cpu')
    assert set(w)==set(named_trainables(net))
    net.load_state_dict(w,strict=False)
@torch.no_grad()
def fixed(net,ds,steps=1,read=True,window=3):
    net.eval()
    batches,y,_=ds
    scores=torch.empty((len(y),4),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for b,ends,ix in batches:scores[ix]=net(b,ends,steps,read,window)
    assert torch.isfinite(scores).all()
    return scores
