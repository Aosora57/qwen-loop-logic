"""Run a QwenLogic script in this process after pinning to an allowed physical GPU."""
import argparse
import os
import runpy
import sys
from pathlib import Path
from gpu_policy import ALLOWED, select

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('index',type=int,choices=ALLOWED)
    p.add_argument('script',type=Path)
    p.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    path=a.script.resolve(strict=True)
    root=Path(__file__).resolve().parent.parent
    if path.suffix!='.py' or not path.is_relative_to(root):
        p.error('Only QwenLogic .py files are supported')
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.index)
    select()
    print(f'Using physical GPU {a.index}',file=sys.stderr)
    sys.path[:0]=[str(path.parent),str(root),str(root/'DepthStudy')]
    sys.argv=[str(path),*a.args]
    runpy.run_path(str(path),run_name='__main__')

if __name__=='__main__':
    main()
