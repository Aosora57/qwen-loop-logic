"""Conditional V42B replication. A positive seed-42 screen informs research review.

This entry point runs one requested seed and phase via RecurStudy/run_on_card.py.
It never queues another phase, seed or card.
"""
import argparse
import json
import os
from pathlib import Path
import sys

if __name__=="__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from attention import latent_util_dispatch as dispatch, latent_util_report as audit
from attention.latent_util_dispatch import train,require,sha,now

ARM = "V42B"
SOURCE = "latent_util_train01"


def screen():
    # The locked audit checks T1C against the U0 manifest and V42B against the
    # three epoch candidates, including exact selected K3 replay and all hashes.
    rows,values,refs = audit.load(SOURCE,[ARM])
    gold = np.array([r["answer"] for r in rows])
    require(len(rows)==1562,"Unexpected development set")
    sources = {}
    for name,run in (("T1C","t101"),(ARM,SOURCE)):
        ref = refs[name]
        path = train.dt.tr.run_dir(run,name,42)
        audit.match(ref,run_id=run,arm=name)
        hashes = ref["sha256"]
        for f in ("config.json","best.pt","train.json","dev.npz","eval_dev.json"):
            require(sha(path/f)==hashes[f],"Seed-42 artifact changed: "+f)
        ev = audit.read(path/"eval_dev.json")
        audit.match(ev,seed=42,split="dev",budgets=[1,2,3],checkpoint_sha256=hashes["best.pt"],
                    dev_sha256=hashes["dev.npz"],train_sha256=hashes["train.json"],
                    config_sha256=hashes["config.json"],eval_index_sha256=sha(audit.INDEX))
        z = audit.load_scores(path/"dev.npz",rows,(1,2,3))[:,2]
        require(np.array_equal(z,values[name+"@3"]),"Independent K3 archive mismatch")
        correct = int((z.argmax(1)==gold).sum())
        require(correct==ref["history"][ref["chosen"]-1]["dev"]["correct"],"Selection count mismatch")
        sources[name] = dict(run_id=run,sha256=hashes,correct=correct,chosen=ref["chosen"])
    net = sources[ARM]["correct"]-sources["T1C"]["correct"]
    require(net>0,"Seed-42 K3 did not improve over T1C")
    return dict(seed=42,split="dev",k=3,n=len(rows),net=net,sources=sources,index_sha256=sha(audit.INDEX))


def checked_card():
    gpu = dispatch.card()
    audit.verify_card(dict(physical_card=gpu,visible_devices_env=os.environ["CUDA_VISIBLE_DEVICES"]))
    return gpu


def run(args):
    require(args.arm==ARM and args.seed in (43,44) and args.deterministic and args.micro_scale==1.
            and args.checkpoint and not (args.smoke and args.eval),"Expected V42B seed 43/44 and locked protocol")
    phase = "eval" if args.eval else "smoke" if args.smoke else "train"
    out = train.dt.tr.run_dir(args.run_id,ARM,args.seed)
    dest = out/f"dispatch_{phase}.json"
    require(args.run_id not in ("reference","t101","latent_token01") and dest.resolve()==dest
            and not dest.exists(),"Unsafe destination or existing dispatch")
    if args.eval:
        require((out/"dispatch_train.json").is_file() and not any((out/k).exists() for k in
                ("dev.npz","initial.npz","eval_dev.json")),"Missing training dispatch or existing eval")
    else:
        require(not out.exists(),"Existing training output")
    policy = Path(dispatch.gpu_policy.__file__).resolve()
    evidence = dict(run_id=args.run_id,arm=ARM,seed=args.seed,wrapper_sha256=sha(Path(__file__)),
                    dispatch_sha256=sha(Path(dispatch.__file__)),audit_sha256=sha(Path(audit.__file__)),
                    launcher_sha256=sha(policy.with_name("run_on_card.py")),gpu_policy_sha256=sha(policy),
                    screen=screen())
    config = out/"config.json"
    if args.eval:
        audit.match(audit.read(out/"dispatch_train.json"),**evidence,phase="train",config_sha256=sha(config),
                    artifact_sha256=sha(out/"train.json"),card=audit.read(config)["environment"]["physical_card"])
    module = train.runner(True)
    module.card = checked_card
    result = module.run(args)
    artifact = out/("eval_dev.json" if args.eval else "train.json")
    env = audit.read(artifact if args.eval else config)["environment"]
    audit.verify_card(env)
    require(env["visible_devices_env"]==os.environ["CUDA_VISIBLE_DEVICES"] and
            env["physical_card"]["physical_index"] in (4,5,6,7),"Saved device differs from dispatch")
    record = dict(**evidence,phase=phase,card=env["physical_card"],config_sha256=sha(config),
                  artifact_sha256=sha(artifact),end_utc=now())
    with dest.open("x",encoding="utf8") as fp:
        json.dump(record,fp,indent=2,allow_nan=False)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--arm",choices=[ARM],required=True)
    p.add_argument("--seed",type=int,choices=(43,44),required=True)
    p.add_argument("--micro-scale",type=float,choices=[1.],default=1.)
    p.add_argument("--deterministic",action="store_true",required=True)
    p.add_argument("--checkpoint",action="store_true",required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--eval",action="store_true")
    run(p.parse_args())
