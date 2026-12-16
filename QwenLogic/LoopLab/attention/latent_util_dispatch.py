"""Dispatch the locked V4 trainer via run_on_card.py on physical GPU 4, 5, 6 or 7."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

if __name__=="__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from attention import latent_util_train as train
from attention.latent_util_train import require, sha
from attention.preservation_timing import gpu_policy, now


def card():
    require(getattr(gpu_policy.select,"active",False),"Use RecurStudy/run_on_card.py")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES","")
    require(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",uuid),
            "Expected one complete GPU UUID")
    listing = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free",
                                       "--format=csv,noheader,nounits"],text=True)
    rows = [[field.strip() for field in row.split(",")] for row in listing.splitlines() if row.strip()]
    require(all(len(row)==3 for row in rows),"Invalid GPU inventory")
    matches = [row for row in rows if row[1]==uuid]
    require(len(matches)==1 and matches[0][0] in ("4","5","6","7"),"Expected physical GPU 4, 5, 6 or 7")
    index = int(matches[0][0])
    require(gpu_policy.physical_uuid(index,rows)==uuid,"Physical GPU UUID mismatch")
    return dict(physical_index=index,uuid=uuid,free_mib=int(matches[0][2]),utc=now())


def run(args):
    require(args.seed==42 and args.micro_scale==1. and args.deterministic and not(args.eval and args.smoke),
            "Expected deterministic seed 42, original microbatch size")
    phase = "eval" if args.eval else "smoke" if args.smoke else "train"
    out = train.dt.tr.run_dir(args.run_id,args.arm,args.seed)
    dest = out/f"dispatch_{phase}.json"
    require(args.arm in train.ARMS and dest.resolve()==dest and not dest.exists(),"Unsafe or existing sidecar")
    policy = Path(gpu_policy.__file__).resolve()
    evidence = dict(wrapper_sha256=sha(Path(__file__)),launcher_sha256=sha(policy.with_name("run_on_card.py")),
                    gpu_policy_sha256=sha(policy))
    module = train.runner(args.checkpoint)
    module.card = card
    result = module.run(args)
    config = out/"config.json"
    artifact = out/("eval_dev.json" if args.eval else "train.json")
    env = json.loads((artifact if args.eval else config).read_text("utf8"))["environment"]
    gpu = env["physical_card"]
    require(gpu["uuid"]==env["visible_devices_env"]==os.environ["CUDA_VISIBLE_DEVICES"] and
            gpu["physical_index"] in (4,5,6,7),"Saved device differs from dispatch")
    record = dict(run_id=args.run_id,arm=args.arm,seed=args.seed,phase=phase,card=gpu,**evidence,
                  config_sha256=sha(config),artifact_sha256=sha(artifact),end_utc=now())
    with dest.open("x",encoding="utf8") as fp:
        json.dump(record,fp,indent=2,allow_nan=False)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--arm",required=True,choices=train.ARMS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--micro-scale",type=float,default=1.)
    p.add_argument("--deterministic",required=True,action="store_true")
    p.add_argument("--checkpoint",action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--eval",action="store_true")
    run(p.parse_args())
