"""S6 matched full training. Replay the frozen dev reference before starting from Qwen."""
import argparse
import gc
import math
import os
from pathlib import Path
import random
import re
import sys
import time

if __name__ == "__main__" and "--deterministic" in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import frozen_sweep as sweep
from attention import decision_train as dt
from rank_audit import require, read, sha, report
import gpu_policy

NAMES = dict(S6E="w4_early_euler", S6H="w4_early_heavy_ball", S6M="w4_middle_euler")
WINDOWS = dict(sweep.plan())
ARMS = {arm: dict(dt.ARMS["E0"], joint_budgets=[2], selection_budget=2,
                  budgets=[1, 2], window=WINDOWS[name]) for arm, name in NAMES.items()}
# Fixed protocol reference, independent of training seed.
SCORES = "16bb60dd09c003a9614d3ee2ed6b696560e6448ce908b9fe54b41eb186d6f88c"
SUMMARY = "0091f1b5a6a8f822f5bb25b839a946719b0743370ceab2fedc3519dd0b262d2b"


def backbone(lm, arm):
    net = sweep.Frozen(lm, "B0")
    net.spec = ARMS[arm]
    net.window = net.spec["window"]
    return net


def reference(arm, info):
    folder = dt.tr.run_dir("frozen01", "B0", 42)
    require(sha(folder/"scores.npz") == SCORES and sha(folder/"summary.json") == SUMMARY,
            "Frozen archive changed")
    meta = read(folder/"summary.json")
    source, cfg, resource, _, arrays, original = sweep.source("decision01", 42)
    name = NAMES[arm]
    require(meta["source"]["sha256"] == resource["sha256"] and meta["index_sha256"] == sha(report.INDEX)
            and meta["code_sha256"]["frozen_sweep.py"] == sha(HERE/"frozen_sweep.py")
            and meta["source_model_sha256"] == info["model_sha256"] == cfg["model_sha256"]
            and meta["precision"] == info["precision"] == cfg["precision"]
            and report._environment(meta["environment"]) == report._environment(info["environment"])
            and all(meta["results"][name][k] == v for k, v in WINDOWS[name].items()),
            "Frozen reference provenance mismatch")
    with np.load(folder/"scores.npz", allow_pickle=False) as data:
        names, z = data["names"].tolist(), data["logits"]
        require(names == ["B0", *WINDOWS] and all(np.array_equal(data[k], v) for k, v in arrays.items())
                and np.array_equal(z[0], original), "Frozen score/index mismatch")
    record = dict(name=name, scores_sha256=SCORES, summary_sha256=SUMMARY,
                  checkpoint_sha256=resource["sha256"]["best.pt"], exact_k1=True, exact_k2=True)
    return record, source/"best.pt", arrays["gold"], (original, z[names.index(name)])


def replay(net, valid, ref):
    record, checkpoint, gold, expected = ref
    require(np.array_equal(valid[1].cpu().numpy(), gold), "Frozen dev labels changed")
    dt.reload_model(net, checkpoint).requires_grad_(False)
    for k, target in enumerate(expected, 1):
        z = dt.predict(net, valid, k, timed=True)[0].cpu().numpy()
        require(np.array_equal(z, target), f"Frozen K{k} logits changed")
    print("Verified frozen K1/K2", record["name"], flush=True)


def run_epochs(net, dataset, valid, cfg, out):
    bs, y, nt = dataset
    device, smoke = y.device, cfg["smoke"]
    scale = cfg["hyperparameters"]["micro_scale"]
    state = dt.training_state(net, device)
    scheduled = 2 if smoke else len(bs) * dt.tr.HYPER["epochs"]
    scheduler = dt.tr._scheduler(state[-1], scheduled)
    rng = random.Random(cfg["seed"])
    history, best, chosen = [], (-1, -math.inf), None
    updates = elapsed = 0
    dt.sync(device, reset=True)
    for epoch in range(1, (1 if smoke else dt.tr.HYPER["epochs"]) + 1):
        net.train()
        order = list(range(len(bs)))
        rng.shuffle(order)
        if smoke:
            order = order[:2]
        num = rows = layer_tokens = 0
        dt.sync(device)
        start = time.perf_counter()
        for j, b in enumerate(order):
            value, grad, _, ks = dt.update(net, dataset, b, 2, scale, state, scheduler)
            require(ks == [2], "Expected fixed K2")
            updates += 1
            num += value
            rows += len(bs[b][2])
            layer_tokens += bs[b][0].numel() * (28 + net.window["width"])
            if smoke or j in (0, 9, len(order)-1) or j % 80 == 79:
                print("update", updates, "batch", b, "K2 loss", num/rows, "grad", grad,
                      "peak", dt.peak(device), flush=True)
        dt.sync(device)
        seconds = time.perf_counter() - start
        elapsed += seconds
        record = dict(epoch=epoch, budget_hist=[0, 0, len(order), 0, 0], layer_tokens=layer_tokens,
                      loss=num/rows, seconds=round(seconds, 3), peak=dt.peak(device))
        if smoke:
            dt.tr.save_state(net, out/"best.pt")
        else:
            dev = dt.score(dt.predict(net, valid, 2)[0], valid[1])
            rank = dev["correct"], -dev["nll"]
            record.update(dev=dev, selected=rank > best)
            if rank > best:
                best, chosen = rank, epoch
                dt.tr.save_state(net, out/"best.pt")
        history.append(record)
        print("epoch", record, flush=True)
    require(updates == scheduled, "Incomplete training")
    return dict(**{k: cfg[k] for k in ("run_id", "seed", "arm", "smoke", "short", "gate_path",
                "params", "new_params", "base_params", "head", "deterministic")},
                updates=updates, train_tokens=nt, layer_tokens=sum(r["layer_tokens"] for r in history),
                selection_k=2, chosen=chosen, history=history, micro_scale=scale,
                total_seconds=round(elapsed, 3), peak_gib=dt.peak(device), device=str(device),
                new_param_delta={}, new_param_grads={})


def evaluate(args, out, info, net, rows, ds, record):
    if (out/"cross.npz").exists():
        raise FileExistsError(out/"cross.npz")
    cfg = read(out/"config.json")
    require(cfg["frozen_replay"] == record and cfg["arm_spec"] == net.spec
            and cfg["hyperparameters"]["micro_scale"] == args.micro_scale, "S6 configuration mismatch")
    meta = dt.evaluate(args, out, info, net, rows, ds)
    original = net.window
    method = "euler" if original["beta"] else "heavy_ball"
    try:
        net.window = WINDOWS[f"w4_{original['position']}_{method}"]
        z, timing = dt.predict(net, ds, 2, timed=True)
    finally:
        net.window = original
    with (out/"cross.npz").open("xb") as fp:
        np.savez_compressed(fp, ids=np.array([str(r["example_id"]) for r in rows]),
                            gold=ds[1].cpu().numpy(), logits=z.cpu().numpy())
    meta.update(cross_method=method, cross_latency=timing, cross_sha256=sha(out/"cross.npz"),
                train_sha256=sha(out/"train.json"), dev_sha256=sha(out/"dev.npz"))
    dt.tr.save_json(out/"eval_dev.json", meta)
    print("cross", method, dt.score(z, ds[1]), timing, flush=True)
    return meta


def run(args):
    require(args.deterministic, "Reproduction requires --deterministic")
    require(0 <= args.seed < 2**32 and 0 < args.micro_scale <= 1, "Invalid seed or micro-scale")
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id)
            and args.run_id not in {"reference", "decision01", "frozen01"}, "Expected a new run ID")
    out = dt.tr.run_dir(args.run_id, args.arm, args.seed)
    require(out.resolve() == out, "Output symlink")
    if not args.eval and out.exists():
        raise FileExistsError(out)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(args.cpu)
    if not args.cpu:
        require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected single CUDA GPU")
        gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        require(args.micro_scale <= (0.25 if gib < 20 else 0.5 if gib < 26 else 1.),
                "Reduce --micro-scale for all matched arms")
    info = dt.provenance(device, ARMS[args.arm])
    for path in (HERE/"frozen_sweep.py", HERE/"momentum_train.py"):
        info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = sha(path)
    ref = reference(args.arm, info)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    train, dev, _ = dt.tr.load_chinese_splits()
    dt.check_dev(dev)
    valid = dt.make_batches(dev, tok, device)
    net = backbone(lm, args.arm).to(device)
    if args.eval:
        return evaluate(args, out, info, net, dev, valid, ref[0])
    replay(net, valid, ref)
    # Never initialize S6 with the replayed decision checkpoint.
    del net, lm
    gc.collect()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = backbone(lm, args.arm).to(device)
    dataset = dt.make_batches(train, tok, device)
    require(len(dataset[0])*dt.tr.HYPER["epochs"] == dt.EXPECTED_UPDATES, "Unexpected schedule")
    cfg = dt.configuration(args, net, info, dataset[2])
    cfg["hyperparameters"]["budget_sampling"] = "fixed K2"
    cfg["frozen_replay"] = ref[0]
    out.mkdir(parents=True, exist_ok=False)
    dt.tr.save_json(out/"config.json", cfg)
    meta = run_epochs(net, dataset, valid, cfg, out)
    if args.smoke:
        ks = cfg["budgets"]
        before = [dt.predict(net, valid, k)[0].cpu() for k in ks]
        del net, lm
        gc.collect()
        _, fresh = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
        loaded = dt.reload_model(backbone(fresh, args.arm).to(device), out/"best.pt")
        for k, z in zip(ks, before, strict=True):
            require(torch.equal(z, dt.predict(loaded, valid, k)[0].cpu()), "Reload logits changed")
        meta.update(eval_budgets=ks, reload_max_diff=0., state_dict_keys_match=True)
    meta.update(checkpoint_sha256=sha(out/"best.pt"), config_sha256=sha(out/"config.json"))
    dt.tr.save_json(out/"train.json", meta)
    print("done", args.arm, "updates", meta["updates"], "chosen", meta["chosen"], flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro-scale", type=float, default=1.)
    p.add_argument("--deterministic", action="store_true", required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--eval", action="store_true")
    args = p.parse_args()
    if not getattr(gpu_policy.select, "active", False):
        p.error("Use RecurStudy/run_on_card.py")
    args.cpu = False
    run(args)


if __name__ == "__main__":
    main()
