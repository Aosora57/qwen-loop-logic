"""Fetch a hash-locked copy of the official Qwen3-0.6B-Base parameters."""
import hashlib,json,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def download(item):
    name=item['Path']
    if name not in {'LICENSE','config.json','generation_config.json','tokenizer.json','tokenizer_config.json','model.safetensors','merges.txt','vocab.json'}:return
    dst=Path('base_model')/name
    for direct in (True,False):
        if not dst.is_file() or dst.stat().st_size!=item['Size']:
            cmd=['curl','-fsSL','--retry','2','--connect-timeout','8','--max-time','300','-C','-','-o',str(dst)]
            if direct:cmd+=['--noproxy','*']
            p=subprocess.run(cmd+['https://modelscope.cn/models/Qwen/Qwen3-0.6B-Base/resolve/master/'+name])
            if p.returncode: continue
        h=hashlib.sha256()
        with dst.open('rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        assert h.hexdigest()==item['Sha256'],name
        print(name,'ok',dst.stat().st_size,flush=True)
        return
    raise OSError(name)
if __name__=='__main__':
    Path('base_model').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download,json.load(open('base_repo.json'))['Data']['Files']))
