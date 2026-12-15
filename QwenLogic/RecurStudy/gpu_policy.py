"""RTX5090 experiment allocation. Resolve physical indices via nvidia-smi before CUDA starts."""
import os
import re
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

def physical_uuid(index, records):
    """Resolve one explicit physical index without falling back to another card."""
    if type(index) is not int or index < 0:
        raise ValueError("Expected a non-negative physical GPU index")
    matches = []
    for i, uuid, _ in records:
        if not re.fullmatch(r"0|[1-9][0-9]*", str(i)):
            raise RuntimeError("Invalid physical GPU index in nvidia-smi")
        if int(i) == index:
            matches.append(uuid)
    if len(matches) != 1:
        raise RuntimeError(f"Physical GPU {index} missing or ambiguous in nvidia-smi")
    uuid = matches[0]
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
        raise RuntimeError(f"Invalid NVIDIA UUID for physical GPU {index}")
    if sum(row[1] == uuid for row in records) != 1:
        raise RuntimeError(f"Duplicate NVIDIA UUID for physical GPU {index}")
    return uuid


def select(*, index=None):
    """An explicit launcher index pins one GPU. Ordinary calls retain the 2/6 policy."""
    if getattr(select, 'active', False):
        if index is not None:
            raise RuntimeError("GPU already selected in this process")
        return
    listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    rows=[[s.strip() for s in line.split(',')] for line in listing.splitlines() if line.strip()]
    if index is None:
        _, uuid = choose(os.environ.get('CUDA_VISIBLE_DEVICES'), rows)
    else:
        uuid = physical_uuid(index, rows)
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    select.active=True
