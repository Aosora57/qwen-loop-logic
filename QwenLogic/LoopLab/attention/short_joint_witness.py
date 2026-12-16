"""T1A/B. Compare archived K1 logits with a native single pass on the same selected weights."""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transfer_report as audit
from attention import transfer_train as train
from attention.transfer_train import dt
from verify_decision import GPU2, check, digest, match, read
import gpu_policy

GPU3 = "GPU-7b6ec12a-3f3a-ca59-5a19-97f0e8217406"
GPU4 = "GPU-9f0d8193-4669-b45d-d421-ca204276a14d"
CARDS = {GPU2: 2, GPU3: 3, GPU4: 4}
REUSE = {"T1A": "S4J", "T1B": "S4A"}


def replay(net, ds, folder, rows):
    dt.reload_model(net, folder/"best.pt")
    scores = dt.predict(net, ds, 1)[0].cpu().numpy()
    with np.load(folder/"dev.npz", allow_pickle=False) as f:
        ids, gold, original = f["ids"], f["gold"], f["logits"][:, 0]
    check(np.array_equal(ids, [r["example_id"] for r in rows])
          and np.array_equal(gold, ds[1].cpu().numpy()), "Dev alignment mismatch")
    check(np.array_equal(scores, original), "Native B0 and archived K1 differ")
    return dict(ids=ids, gold=gold, logits=scores)


def run(run_id, source_run, seeds):
    check(getattr(gpu_policy.select, "active", False) and os.environ.get("CUDA_VISIBLE_DEVICES") in CARDS,
          "Use run_on_card.py with a registered physical card")
    check(run_id not in (source_run, "reference", "decision01") and seeds and len(set(seeds)) == len(seeds)
          and set(seeds) <= {42, 43, 44}, "Invalid target or seeds")
    outputs = {(a, s): dt.tr.run_dir(run_id, a, s) for a in REUSE for s in seeds}
    for p in outputs.values():
        if p.exists() or p.resolve() != p:
            raise FileExistsError(p)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    device = dt.select_device()
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA device")
    rows = dt.tr.load_chinese_splits()[1]
    index = dt.check_dev(rows)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    ds = dt.make_batches(rows, tok, device)
    net = dt.Decision(lm, "B0").to(device)
    shared, results = {}, []
    for (arm, seed), out in outputs.items():
        src = REUSE[arm]
        folder = dt.tr.run_dir(source_run, src, seed)
        torch.manual_seed(seed)
        _, ref = audit.load(folder.parents[1], src, seed, index, shared)
        match(ref["hyperparameters"], micro_scale=1., microbatch_token_budget=2350)
        info = train.provenance(device, train.ARMS[src])
        dt._check_provenance(read(folder/"config.json"), info)
        data = replay(net, ds, folder, index)
        record = dict(run_id=run_id, source_run=source_run, arm=arm, source_arm=src, seed=seed, split="dev",
                      n=len(rows), chosen=ref["chosen"], source_hashes=ref["sha256"], exact_k1=True,
                      k1_max_abs_diff=0., script_sha256=digest(Path(__file__)), provenance=info)
        results.append((out, data, record))
        print(arm, seed, "K1 exact", data["logits"].shape, flush=True)
    for out, data, record in results:
        out.mkdir(parents=True, exist_ok=False)
        with (out/"single.npz").open("xb") as f:
            np.savez_compressed(f, **data)
        record["single_sha256"] = digest(out/"single.npz")
        audit.ranks.write(out/"witness.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="t101")
    p.add_argument("--source-run", default="transfer01")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    run(**vars(p.parse_args()))
