"""Observe a formal T1C run without changing its update, optimizer or sampling."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import short_joint as joint

STEPS = (0, 400, 801)
tr = joint.dt.tr
require = joint.require


def write(path, obj):
    with path.open("x", encoding="utf8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2, allow_nan=False)


class Capture:
    def __init__(self, run_id, seed, update):
        self.out = tr.run_dir(run_id, "T1C", seed)
        self.folder = self.out/"probes"
        require(self.out.resolve() == self.out and not self.out.exists(), "Expected new T1C run")
        self.meta = dict(run_id=run_id, arm="T1C", seed=seed, steps=list(STEPS), dtype="bfloat16",
                         script_sha256=tr.sha256_file(Path(__file__)), checkpoints=[])
        self.step = 0
        self.update = update

    def save(self, net):
        start = time.perf_counter()
        if self.step == 0:
            cfg = self.out/"config.json"
            config = json.loads(cfg.read_text(encoding="utf8"))
            require(all(config[k] == self.meta[k] for k in ("arm", "seed", "run_id")) and
                    config["deterministic"] and not config["smoke"] and not config["short"],
                    "Unexpected T1C configuration")
            self.folder.mkdir(exist_ok=False)
            self.meta["config_sha256"] = tr.sha256_file(cfg)
        state = net.state_dict()
        require(state and all(t.dtype == torch.bfloat16 for t in state.values()), "Expected BF16 state_dict")
        path = self.folder/f"step{self.step:03d}.pt"
        with path.open("xb") as fp:
            torch.save(state, fp)
        record = dict(step=self.step, file=path.name, sha256=tr.sha256_file(path), bytes=path.stat().st_size,
                      tensors=len(state), seconds=time.perf_counter()-start)
        self.meta["checkpoints"].append(record)
        write(path.with_suffix(".json"), dict(record, config_sha256=self.meta["config_sha256"],
                                              script_sha256=self.meta["script_sha256"]))
        print("probe", self.step, path, record["sha256"], "seconds", record["seconds"], flush=True)

    def __call__(self, net, *args, **kwargs):
        if self.step == 0:
            self.save(net)
        result = self.update(net, *args, **kwargs)
        self.step += 1
        if self.step in STEPS:
            self.save(net)
        return result

    def finish(self):
        records = self.meta["checkpoints"]
        require(self.step == STEPS[-1] and tuple(r["step"] for r in records) == STEPS, "Incomplete capture")
        self.meta.update(train_sha256=tr.sha256_file(self.out/"train.json"),
                         capture_seconds=sum(r["seconds"] for r in records))
        write(self.folder/"summary.json", self.meta)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arm", required=True, choices=["T1C"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", required=True, action="store_true")
    parser.add_argument("--micro-scale", type=float, default=1.)
    args = parser.parse_args()
    from attention.preservation_timing import card
    gpu = card()
    original = joint.transfer.update
    observer = Capture(args.run_id, args.seed, original)
    observer.meta["card"] = gpu
    joint.transfer.update = observer
    try:
        joint.main()
    finally:
        joint.transfer.update = original
    observer.finish()


if __name__ == "__main__":
    main()
