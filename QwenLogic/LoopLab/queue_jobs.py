"""Chain this study's own jobs on the already selected card."""
import time,sys,subprocess,os,shlex
from pathlib import Path
log=Path('logs')
log.mkdir(exist_ok=True)
def wait(name):
    import re
    assert re.fullmatch('[a-zA-Z0-9_-]+',name)
    pid=int((log/(name+'.pid')).read_text())
    while True:
        try:
            if Path(f'/proc/{pid}/cwd').resolve()!=Path.cwd():break
            if Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
        except OSError:break
        time.sleep(3)
    done=(log/(name+'.log')).read_text().strip().splitlines()[-1]
    if not done.startswith('DONE'):raise RuntimeError((name,done))
if __name__=='__main__':
    if sys.argv[1]!='none':wait(sys.argv[1])
    for command in sys.argv[2:]:
        name,*args=shlex.split(command)
        assert args[0] in ['inner.py','features.py','external.py','budgets.py','combined.py','feedback.py']
        with (log/(name+'.log')).open('x') as f:
            p=subprocess.Popen([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT)
            print('started',name,p.pid,flush=True)
            (log/(name+'.pid')).write_text(str(p.pid))
            assert p.wait()==0,name
        print('finished',name,flush=True)
    print('DONE queue',flush=True)
