"""Run a QwenLogic script in this process after pinning to one explicitly requested physical GPU."""
import argparse
import os
import re
import runpy
import sys
from pathlib import Path
from gpu_policy import select

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('index', help='non-negative physical GPU index from nvidia-smi')
    p.add_argument('script',type=Path)
    p.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if not re.fullmatch(r'0|[1-9][0-9]*', a.index):
        p.error('Expected a non-negative decimal GPU index without leading zeros')
    path=a.script.resolve(strict=True)
    root=Path(__file__).resolve().parent.parent
    if path.suffix!='.py' or not path.is_relative_to(root):
        p.error('Only QwenLogic .py files are supported')
    try:
        select(index=int(a.index))
    except (RuntimeError, ValueError) as error:
        p.error(str(error))
    print(f"Using physical GPU {a.index} ({os.environ['CUDA_VISIBLE_DEVICES']})",file=sys.stderr)
    sys.path[:0]=[str(path.parent),str(root),str(root/'DepthStudy')]
    sys.argv=[str(path),*a.args]
    runpy.run_path(str(path),run_name='__main__')

if __name__=='__main__':
    main()
