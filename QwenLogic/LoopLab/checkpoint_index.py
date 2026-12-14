"""Build study manifests without collecting temporary hidden states."""
import hashlib,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
def digest(f):
    d=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(4<<20),b''):d.update(b)
    return d.hexdigest()
def emit(files,name):
    items=sorted(set(files))
    assert len(items)>0
    lines=[f'{digest(f)}  {f.relative_to(here).as_posix()}\n' for f in items]
    (here/name).write_bytes(''.join(lines).encode())
    print(name,len(items))
if __name__=='__main__':
    if '--weights' in sys.argv:
        w=list((here/'runs').glob('*.pt'))
        assert len(w)==32,len(w)
        emit(w,'CHECKPOINTS.sha256')
    if '--reports' in sys.argv:
        folders=['data','runs','logs']
        files=[p for p in here.glob('*') if p.suffix in ('.py','.md','.json','.csv')]
        files+=[p for sub in folders for p in (here/sub).rglob('*') if p.suffix in ('.npz','.npy','.json','.log','.csv')]
        emit(files,'ARTIFACTS.sha256')
