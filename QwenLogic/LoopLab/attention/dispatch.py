"""Linux dispatch for attention training on GPU 2/3 and dev evaluation on GPU 2."""
import argparse
from collections import deque
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile

if __name__ == "__main__":
    sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import attention_report as report

PYTHON = report.ROOT / ".venv/bin/python"
RUNNER = LAB.parent / "RecurStudy/run_on_card.py"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def state(args, task):
    """Return the next step only after validating the existing cell."""
    arm, seed = task
    root = report.ATT_DIR / args.run_id
    path = root / arm / f"s{seed}"
    for folder in (root, path.parent, path):
        require(not folder.is_symlink(), f"Refusing symlink {folder}")
    if not path.exists():
        return "train"
    for item in path.iterdir():
        require(not item.is_symlink() and item.suffix not in (".tmp", ".part"),
                f"Unsafe or partial output: {item}")

    def read(name, **fields):
        data = json.loads((path / name).read_text("utf8"))
        for key, value in dict(fields, arm=arm, seed=seed, run_id=args.run_id).items():
            require(data.get(key) == value, f"{path}/{name}: expected {key}={value}")
        return data

    budgets = report.ARM_BUDGETS[arm]
    k = 1 if budgets == [1] else 3
    cfg = read("config.json", smoke=False, budgets=budgets, selection_budget=k)
    hp = cfg["hyperparameters"]
    require(hp["micro_scale"] == args.micro_scale and hp["epochs"] == 3,
            f"Training settings mismatch: {path}")
    index_hash = report._file_sha256(report.INDEX)
    require(cfg["data"]["manifest"]["eval_index_sha256"] == index_hash, f"Wrong index: {path}")
    train = read("train.json", smoke=False, updates=801, selection_k=k, device="cuda",
                 micro_scale=args.micro_scale, params=cfg["params"], new_params=cfg["new_params"])
    history = train["history"]
    delta = train["new_param_delta"]  # Written only after the last epoch and gradient checks.
    require([r["epoch"] for r in history] == [1, 2, 3] and train["chosen"] in (1, 2, 3)
            and history[train["chosen"] - 1]["selected"]
            and set(delta) == set(cfg["new_param_names"])
            and bool(delta) == (arm in ("E4", "E5", "E6", "E7"))
            and all(math.isfinite(x) and x > 0 for x in delta.values()),
            f"Unfinished training: {path}")
    checkpoint = path / "best.pt"
    require(zipfile.is_zipfile(checkpoint), f"Invalid checkpoint: {checkpoint}")
    if not (path / "eval_dev.json").exists() and not (path / "dev.npz").exists():
        return "dev"
    rows = report.index_rows("dev")
    read("eval_dev.json", split="dev", device="cuda", budgets=budgets, n=len(rows),
         checkpoint_sha256=report._file_sha256(checkpoint), eval_index_sha256=index_hash)
    report._load_cell(root, arm, seed, "dev", args.run_id, rows)
    return "done"


def command(args, task, step, card):
    arm, seed = task
    script = "attention_train.py" if step == "train" else "attention_eval.py"
    extra = ["--micro-scale", str(args.micro_scale)] if step == "train" else ["--split", "dev"]
    return [str(PYTHON), "-u", str(RUNNER), str(card), script, "--run-id", args.run_id,
            "--arm", arm, "--seed", str(seed), *extra]


def schedule(queues, launch, validate):
    active = {}
    try:
        while active or any(queues.values()):
            for card, (proc, step, task) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                del active[card]
                require(code == 0, f"GPU {card} {task} {step} exited {code}")
                expected = "dev" if step == "train" else "done"
                require(validate(task) == expected, f"Missing or unexpected output: {task} {step}")
                if expected == "dev":
                    queues["dev"].append(task)
                print(f"Finished GPU {card} {task} {step}", flush=True)
            for card in (2, 3):
                step = "dev" if card == 2 and queues["dev"] else "train"
                if card in active or not queues[step]:
                    continue
                if any(proc.poll() is not None for proc, _, _ in active.values()):
                    break  # Handle exits before issuing more work.
                task = queues[step].popleft()
                active[card] = (launch(task, step, card), step, task)
            if active:
                time.sleep(1)
    finally:
        for proc, _, _ in active.values():
            proc.wait()  # A failed peer stops dispatch, without interrupting a live writer.


def dispatch(args, lock=None):
    queues = {"train": deque(), "dev": deque()}
    for seed in args.seeds:
        for arm in args.arms:
            task = (arm, seed)
            step = state(args, task)
            print(f"{arm} s{seed}: " + {"train": "train GPU 2/3 -> dev GPU 2",
                  "dev": "dev GPU 2", "done": "verified, skip"}[step], flush=True)
            if step != "done":
                queues[step].append(task)
    if args.dry_run or not any(queues.values()):
        return

    logs = report.ATT_DIR / args.run_id / "logs"
    require(not logs.is_symlink(), f"Refusing symlink {logs}")
    logs.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="dispatch-", dir=logs))
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="3",
               OPENBLAS_NUM_THREADS="1", PYTHONPATH="../RecurStudy:..:../DepthStudy")
    env.pop("PYTHONOPTIMIZE", None)
    require(env.get("ATTENTION_DEVICE", "").lower() != "cpu", "Unset ATTENTION_DEVICE=cpu")

    def launch(task, step, card):
        arm, seed = task
        require(state(args, task) == step, f"Output changed since planning: {task}")
        cmd = command(args, task, step, card)
        log = folder / f"{arm}.s{seed}.{step}.gpu{card}.log"
        print(f"Start {shlex.join(cmd)} -> {log}", flush=True)
        with log.open("x") as f:
            print(shlex.join(cmd), file=f, flush=True)
            return subprocess.Popen(cmd, cwd=LAB, env=env, stdout=f, stderr=subprocess.STDOUT,
                                    pass_fds=(lock,))

    schedule(queues, launch, lambda task: state(args, task))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arms", nargs="+", choices=report.ARM_BUDGETS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--micro-scale", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_id) or args.run_id == "reference":
        parser.error("Invalid run ID")
    if not 0 < args.micro_scale <= 1 or any(not 0 <= n <= 4294967295 for n in args.seeds):
        parser.error("Invalid micro-scale or seed")
    if any(len(set(items)) != len(items) for items in (args.arms, args.seeds)):
        parser.error("Duplicate arms or seeds")
    if args.dry_run:
        return dispatch(args)
    report.ATT_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(report.ATT_DIR, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(args, fd)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
        sys.exit(f"Dispatch stopped: {error}")
