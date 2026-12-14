"""Live inference is opt-in. Do not store host-specific values in Git."""
import os
import shlex
from pathlib import PurePosixPath

def remote_command(depth=False):
    host = os.environ.get('QWEN_SSH_HOST', '').strip()
    root = os.environ.get('QWEN_REMOTE_DIR', '').strip()
    if not host or host.startswith('-') or not root.startswith('/'):
        raise RuntimeError('请配置 QWEN_SSH_HOST 和 QWEN_REMOTE_DIR，后者须为远端 QwenLogic 绝对路径。')
    python = os.environ.get('QWEN_REMOTE_PY', 'python3')
    folder = PurePosixPath(root)
    cwd = folder / 'DepthStudy' if depth else folder
    script = 'try_question.py' if depth else 'predict.py'
    runner = str(folder / 'RecurStudy' / 'run_on_card.py')
    command = shlex.join([python, '-X', 'utf8', runner, '2', script])
    return host, f'cd {shlex.quote(str(cwd))} && OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 {command}'
