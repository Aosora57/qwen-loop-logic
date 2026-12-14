"""RTX5090 experiment allocation. Resolve physical indices via nvidia-smi before CUDA starts."""
import os
import subprocess
ALLOWED=(2,6)
def choose(mask,records):
    permitted={int(i):(uuid,int(free)) for i,uuid,free in records if int(i) in ALLOWED}
    if not permitted:raise RuntimeError('本轮只能使用物理 GPU 2 或 6，没有找到可用卡。')
    if mask is not None:
        allow={str(i):i for i in permitted}
        allow.update({uuid:i for i,(uuid,_) in permitted.items()})
        request=[s.strip() for s in mask.split(',')]
        if not request or any(s not in allow for s in request):
            raise RuntimeError('本轮仅允许物理 GPU 2 或 6，已拒绝当前 GPU 设置。')
        ids=[allow[s] for s in request]
    else:ids=list(permitted)
    best=max(ids,key=lambda i:permitted[i][1])
    return best,permitted[best][0]
def select():
    if getattr(select,'active',False):return
    listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    rows=[[s.strip() for s in line.split(',')] for line in listing.splitlines() if line.strip()]
    idx,uuid=choose(os.environ.get('CUDA_VISIBLE_DEVICES'),rows)
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    select.active=True
