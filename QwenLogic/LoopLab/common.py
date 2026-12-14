from pathlib import Path
import sys, time, json, os, math, random, argparse
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'RecurStudy'),str(HERE.parent),str(HERE.parent/'DepthStudy')]
from gpu_policy import select
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
import corpus
from core import base, Mid, get, batches, prepare
from evaluate import setup
OUT=HERE/'runs'
OUT.mkdir(exist_ok=True)
def save(p,obj):
    temp=p.with_suffix(p.suffix+'.part')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
    temp.replace(p)
def save_net(net,p):
    tmp=p.with_suffix('.tmp')
    torch.save(net.state_dict(),tmp)
    tmp.replace(p)
def init(seed):
    select()
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    random.seed(seed)
    print('physical',os.environ['CUDA_VISIBLE_DEVICES'],'seed',seed,'torch',torch.__version__,flush=True)
def parts():
    tr,dv,te=corpus.load()
    ext=HERE.parent/'RecurStudy'/'external'
    a=HERE.parent/'data'
    return dict(train=tr,dev=dv,aux=get(HERE/'data/aux_train.json'),test=te,
                fresh=get(HERE/'data/fresh.json'),national=get(a/'external.json')+get(a/'extra.json'),
                mtr=get(ext/'mtr.json'),ceval=get(ext/'ceval.json'))
EVAL=('dev','test','fresh','national','mtr','ceval')
def score(x,y):
    z=x.float()
    assert torch.isfinite(z).all()
    p=z.softmax(-1); y=y.long()
    return dict(correct=int((z.argmax(-1)==y).sum()),n=len(y),pct=round(float((z.argmax(-1)==y).float().mean())*100,4),
        nll=round(float(F.cross_entropy(z,y)),6),brier=round(float(((p-F.one_hot(y,4))**2).sum(-1).mean()),6))
def loss(z,y):
    z=z.float()
    return F.cross_entropy(z,y,reduction='none')+.5*(z.softmax(-1)-F.one_hot(y,4)).square().sum(-1)
def store_scores(folder,key,rows,z):
    folder.mkdir(exist_ok=True,parents=True)
    arr=z.detach().float().cpu().numpy()
    assert np.isfinite(arr).all() and len(rows)==len(arr) and arr.shape[-1]==4
    np.savez_compressed(folder/(('aux_train' if key=='aux' else key)+'.npz'),ids=np.array([str(r['example_id']) for r in rows]),gold=np.array([r['answer'] for r in rows]),logits=arr)
