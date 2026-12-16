"""S5: frozen B0 four-order train cache and single-pass neutral-tree student.

From LoopLab via ../RecurStudy/run_on_card.py <physical index> attention/tree_distill.py:
    --cache   --run-id s5cache01 --source-run decision01
    --smoke   --run-id s5smoke01
              --run-id s501
    --eval    --run-id s501
    --permute --run-id perms501 --source-run s501
"""
import argparse
import gc
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import decision_train as dt, permutation as perm
from attention.decision import Decision, ARMS
from attention.rank_audit import read, require, sha, write, report
from common import loss, score

WEIGHT = 0.2
SPEC = ARMS["R2C"]


def extra_sources():
    return {str(p.relative_to(dt.tr.ROOT)): sha(p) for p in (Path(__file__).resolve(), HERE/"permutation.py")}


def provenance(device):
    info = dt.provenance(device, SPEC)
    info["source_sha256"].update(extra_sources())
    return info


def identity(rows):
    # Training IDs are not unique. Hash the full canonical row and retain its ordinal.
    def row_hash(r):
        data = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()
    return dict(ids=np.array([str(r["example_id"]) for r in rows]),
                row_sha256=np.array([row_hash(r) for r in rows]),
                gold=np.array([r["answer"] for r in rows]),
                keep=np.array([not perm.risks(r) for r in rows]))


def teacher_targets(position_logits, keep):
    """T=1. Map slot probabilities back to content before averaging. Risk rows have zero mass."""
    z = np.asarray(position_logits, dtype=np.float64)
    require(z.shape == (len(keep), 4, 4) and keep.dtype == bool and np.isfinite(z).all(),
            "Invalid teacher logits or mask")
    probs = np.exp(z - z.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    soft = np.take_along_axis(probs, perm.ORDERS.argsort(1)[None], axis=2).mean(1)
    soft[~keep] = 0
    return soft.astype(np.float32)


def source_files(run, seed):
    folder = dt.tr.run_dir(run, "B0", seed)
    cfg, train = read(folder/"config.json"), read(folder/"train.json")
    for obj in (cfg, train):
        report._expect(obj, run_id=run, arm="B0", seed=seed, deterministic=True,
                       smoke=False, short=False, gate_path="P0", params=596049920, new_params=0)
    hp = dict(dt.tr.HYPER, micro_scale=1., microbatch_token_budget=dt.tr.MICRO_TOKEN_BUDGET,
              optimizer_fused=True, budget_sampling="uniform 1..4 for partition, execute K=1")
    report._expect(cfg, arm_spec=ARMS["B0"], **ARMS["B0"], hyperparameters=hp, tied_embeddings=True)
    report._expect(train, updates=dt.EXPECTED_UPDATES, selection_k=1)
    best = max(train["history"], key=lambda row: (row["dev"]["correct"], -row["dev"]["nll"], -row["epoch"]))
    require(len(train["history"]) == 3 and train["chosen"] == best["epoch"]
            and dt._evaluation_path(cfg, folder) == "P0", "Invalid teacher selection or hashes")
    return folder, cfg, dict(checkpoint=train["checkpoint_sha256"], config=train["config_sha256"],
                             train=sha(folder/"train.json"), chosen=train["chosen"])


def new_folder(run, arm, seed):
    path = dt.tr.run_dir(run, arm, seed)
    require(path.resolve() == path and not path.exists(), f"Unsafe or existing output {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


@torch.no_grad()
def build_cache(args, device, rows):
    folder, cfg, hashes = source_files(args.source_run, args.seed)
    info = dt.provenance(device, ARMS["B0"])
    dt._check_provenance(cfg, info)
    out = new_folder(args.run_id, "B0", args.seed)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = dt.reload_model(Decision(lm, "B0").to(device), folder/"best.pt").requires_grad_(False)
    arrays = identity(rows)
    logits, costs = [], {}
    dt.sync(device, reset=True)
    start = time.perf_counter()
    for j, (name, order) in enumerate(zip(perm.NAMES, perm.ORDERS, strict=True)):
        rotated = [perm.rotated(r, order) for r in rows] if j else rows
        ds = dt.make_batches(rotated, tok, device)
        require(np.array_equal(ds[1].cpu().numpy(), order.argsort()[arrays["gold"]]), "Rotated label mismatch")
        z, timing = dt.predict(net, ds, 1)
        logits.append(z.cpu().numpy())
        costs[name] = dict(**timing, train_tokens=ds[2], layer_tokens=sum(x.numel()*28 for x, _, _ in ds[0]))
        print(name, costs[name], flush=True)
        del ds
    seconds = time.perf_counter() - start
    position_logits = np.stack(logits, axis=1)
    soft = teacher_targets(position_logits, arrays["keep"])
    path = out/"teacher.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays, position_logits=position_logits, orders=perm.ORDERS, soft=soft)
    meta = dict(run_id=args.run_id, arm="B0", seed=args.seed, source_run=args.source_run, split="train",
                n=len(rows), kept=int(arrays["keep"].sum()), orders=perm.NAMES, temperature=1.,
                teacher=hashes, cache_sha256=sha(path), script_sha256=extra_sources(), provenance=info,
                seconds_including_tokenization=seconds, peak_gib=dt.peak(device), costs=costs)
    write(out/"summary.json", meta)
    print(out, "eligible", meta["kept"], "/", len(rows), flush=True)
    return meta


def load_cache(cache_run, source_run, seed, rows):
    folder = dt.tr.run_dir(cache_run, "B0", seed)
    _, cfg, hashes = source_files(source_run, seed)
    path = folder/"teacher.npz"
    meta = read(folder/"summary.json")
    report._expect(meta, run_id=cache_run, arm="B0", seed=seed, source_run=source_run,
                   split="train", n=len(rows), teacher=hashes, cache_sha256=sha(path),
                   orders=perm.NAMES, temperature=1., script_sha256=extra_sources())
    dt._check_provenance(cfg, meta["provenance"])
    expected = identity(rows)
    with np.load(path, allow_pickle=False) as data:
        for key, values in dict(**expected, orders=perm.ORDERS).items():
            require(np.array_equal(values, data[key]), f"Cache alignment mismatch: {key}")
        soft = teacher_targets(data["position_logits"], expected["keep"])
        require(data["position_logits"].dtype == data["soft"].dtype == np.float32 and
                np.array_equal(data["soft"], soft) and meta["kept"] == int(expected["keep"].sum()),
                "Invalid content probabilities")
    link = dict(cache_run=cache_run, source_run=source_run, teacher=hashes, kept=meta["kept"],
                weight=WEIGHT, cache_sha256=meta["cache_sha256"], summary_sha256=sha(folder/"summary.json"))
    return soft, link, meta


def objective(logits, y, targets):
    # Risk rows have zero soft-label mass. Keep the ordinary supervised term for every example.
    return loss(logits, y) - WEIGHT * (targets * logits.float().log_softmax(-1)).sum(-1)


def update(net, ds, targets, b, budget, scale, state, scheduler):
    batches, y, _ = ds
    x, pos, ix = batches[b]
    params, master, opt = state
    size = dt.tr._micro_size(x, budget, scale)
    net.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    total = 0.
    for start in range(0, len(ix), size):
        sel = slice(start, start + size)
        ids = ix[sel]
        with dt.autocast_ctx(x.device):
            val = objective(net(x[sel], pos[sel], 1), y[ids], targets[ids]).sum() / len(ix)
        part = float(val.detach())
        require(math.isfinite(part), "Nonfinite loss")
        val.backward()
        total += part * len(ix)
    grads = {n: float(p.grad.abs().max()) for n,p in net.named_parameters() if n.startswith("head.")}
    with torch.no_grad():
        for p, f in zip(params, master, strict=True):
            require(p.grad is not None, "Disconnected trainable parameter")
            f.grad = p.grad.float()
            p.grad = None
    norm = torch.nn.utils.clip_grad_norm_(master, dt.tr.HYPER["grad_clip"], error_if_nonfinite=True)
    opt.step()
    scheduler.step()
    with torch.no_grad():
        for dtype in {p.dtype for p in params}:
            pairs = [(p, m) for p, m in zip(params, master, strict=True) if p.dtype == dtype]
            torch._foreach_copy_(*zip(*pairs))
    opt.zero_grad(set_to_none=True)
    return total, float(norm), grads


def train(net, train_ds, dev_ds, targets, cfg, out):
    bs, y, nt = train_ds
    device, seed, smoke = y.device, cfg["seed"], cfg["smoke"]
    scale = cfg["hyperparameters"]["micro_scale"]
    state = dt.training_state(net, device)
    expected = 2 if smoke else dt.EXPECTED_UPDATES
    scheduler = dt.tr._scheduler(state[-1], expected)
    rng, budget_rng = random.Random(seed), random.Random(2026 + seed)
    heads = {n: p for n, p in net.named_parameters() if n.startswith("head.")}
    initial = {n: p.detach().clone() for n, p in heads.items()}
    gradients = dict.fromkeys(heads, 0.)
    history, best, chosen = [], (-1, -math.inf), None
    elapsed = updates = 0
    dt.sync(device, reset=True)
    for epoch in range(1, 2 if smoke else dt.tr.HYPER["epochs"] + 1):
        net.train()
        batches = dt.tr._epoch_batches(len(bs), rng, budget_rng)
        if smoke:
            batches = [(batches[0][0], 1), (batches[1][0], 4)]
        num = seen = layer_tokens = 0
        dt.sync(device)
        start = time.perf_counter()
        for j, (b, budget) in enumerate(batches):
            value, norm, grads = update(net, train_ds, targets, b, budget, scale, state, scheduler)
            updates += 1
            for name in heads:
                gradients[name] = max(gradients[name], grads[name])
            layer_tokens += bs[b][0].numel() * 28
            num += value
            seen += len(bs[b][2])
            if smoke or j in (0, 9, len(batches)-1) or j % 80 == 79:
                print("update", updates, "loss", num/seen, "grad", norm, "peak", dt.peak(device), flush=True)
        dt.sync(device)
        seconds = time.perf_counter() - start
        elapsed += seconds
        record = dict(epoch=epoch, budget_hist=[0,len(batches),0,0,0], layer_tokens=layer_tokens,
                      loss=num/seen, seconds=round(seconds, 3), peak=dt.peak(device))
        if smoke:
            dt.tr.save_state(net, out/"best.pt")
        else:
            dev = score(dt.predict(net, dev_ds, 1)[0], dev_ds[1])
            rank = dev["correct"], -dev["nll"]
            record.update(dev=dev, selected=rank > best)
            if rank > best:
                best, chosen = rank, epoch
                dt.tr.save_state(net, out/"best.pt")
        history.append(record)
        print("epoch", record, flush=True)
    delta = {n: float((p.detach() - initial[n]).abs().max()) for n,p in heads.items()}
    require(updates == expected and len(heads) == 2 and
            all(0 < v < math.inf for v in [*delta.values(), *gradients.values()]), "Incomplete training")
    return dict(**{k: cfg[k] for k in ("run_id", "seed", "arm", "smoke", "short", "gate_path",
                                      "params", "new_params", "base_params", "head", "deterministic", "distillation")},
                updates=updates, train_tokens=nt, layer_tokens=sum(r["layer_tokens"] for r in history),
                selection_k=1, chosen=chosen, history=history, micro_scale=scale,
                total_seconds=round(elapsed, 3), peak_gib=dt.peak(device), device=str(device),
                new_param_delta=delta, new_param_grads=gradients)


def verified_student(run, seed, link, info):
    folder = dt.tr.run_dir(run, "S5", seed)
    cfg, meta = read(folder/"config.json"), read(folder/"train.json")
    for obj in (cfg, meta):
        report._expect(obj, arm="S5", run_id=run, seed=seed, deterministic=True, smoke=False,
                       short=False, gate_path="P0", distillation=link)
    report._expect(cfg, arm_spec=SPEC, **SPEC)
    report._expect(meta, selection_k=1, updates=dt.EXPECTED_UPDATES)
    require(dt._evaluation_path(cfg, folder) == "P0", "Unexpected checkpoint")
    dt._check_provenance(cfg, info)
    return folder, cfg, meta


def rotate(args, folder, cfg, meta, net, dev, tok, device):
    ev = read(folder/"eval_dev.json")
    hashes = {name: sha(folder/name) for name in ("config.json", "train.json", "eval_dev.json", "dev.npz")}
    hashes.update({"best.pt": meta["checkpoint_sha256"], "eval_index.csv": sha(report.INDEX),
                   "dev_zh.txt": sha(dt.tr.DATA_DIR/"dev_zh.txt"), "model": cfg["model_sha256"]})
    report._expect(ev, split="dev", n=len(dev), config_sha256=hashes["config.json"],
                   checkpoint_sha256=hashes["best.pt"], eval_index_sha256=hashes["eval_index.csv"],
                   train_sha256=hashes["train.json"], dev_sha256=hashes["dev.npz"],
                   **{k: cfg[k] for k in ("run_id", "seed", "arm", "budgets", "head", "tree", "distillation",
                                           "deterministic", "source_sha256", "model_sha256", "precision")})
    index = dt.check_dev(dev)
    with np.load(folder/"dev.npz", allow_pickle=False) as d:
        ids, gold, z = d["ids"], d["gold"], d["logits"]
    report.validate_score_arrays(ids, gold, z, index, [1])
    excluded = perm.exclusions(dev)
    keep = np.array([i not in excluded for i in ids])
    out = new_folder(args.run_id, args.arm, args.seed)
    dt.reload_model(net, folder/"best.pt").requires_grad_(False)
    logits = perm.replay(net.eval(), dev, tok, device, 1, z[:, 0],
                         partial(dt.make_batches, tree_mode="R2C"), neutral=True)
    metrics, outputs = perm.analyze(logits, gold, keep)
    with (out/"dev.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids, gold=gold, groups=np.array([r["stem_group"] for r in index]), **outputs)
    write(out/"excluded.json", excluded)
    summary = dict(**vars(args), split="dev", k=1, n_all=len(dev), excluded=len(excluded),
                   orders=perm.NAMES, original_exact=True, original_full_pct=float(100*(z[:,0].argmax(1)==gold).mean()),
                   source_sha256=hashes, script_sha256=extra_sources(), scores_sha256=sha(out/"dev.npz"),
                   environment=dt.tr.env_info(device, dt.tr.MODEL_DIR), metrics=metrics)
    write(out/"summary.json", summary)
    print(out, metrics, flush=True)
    return summary


def run(args):
    import gpu_policy
    require(getattr(gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py")
    require(0 <= args.seed < 2**32 and args.run_id != args.source_run and
            (args.cache or len({args.run_id, args.source_run, args.cache_run}) == 3) and
            all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", n) for n in
                (args.source_run, args.run_id, args.cache_run)), "Invalid run or seed")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(False)
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one visible CUDA device")
    gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    require(0 < args.micro_scale <= (0.25 if gib < 20 else 0.5 if gib < 26 else 1.0), "Invalid micro-scale")
    rows, dev, _ = dt.tr.load_chinese_splits()
    require(len(rows) == 12126, "Training row count mismatch")
    if args.cache:
        return build_cache(args, device, rows)
    teacher = args.source_run
    if args.permute:
        cfg_path = dt.tr.run_dir(args.source_run, args.arm, args.seed)/"config.json"
        teacher = read(cfg_path)["distillation"]["source_run"]
    soft, link, cache = load_cache(args.cache_run, teacher, args.seed, rows)
    info = provenance(device)
    expected = cache["provenance"]
    # Require an identical base environment and recipe. Tree/student code adds extra hashes.
    dt._check_provenance(dict(expected, data=dict(manifest=expected["data_manifest"])),
                         dict(info, source_sha256={p: info["source_sha256"][p] for p in expected["source_sha256"]}))
    dt.check_dev(dev)
    if args.eval or args.permute:
        src = args.source_run if args.permute else args.run_id
        out, cfg, meta = verified_student(src, args.seed, link, info)
    else:
        out = new_folder(args.run_id, args.arm, args.seed)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = Decision(lm, "R2C").to(device)
    if args.permute:
        return rotate(args, out, cfg, meta, net, dev, tok, device)
    valid = dt.make_batches(dev, tok, device, "R2C")
    if args.eval:
        ev = dt.evaluate(args, out, info, net, dev, valid)
        ev.update(distillation=link, train_sha256=sha(out/"train.json"), dev_sha256=sha(out/"dev.npz"))
        dt.tr.save_json(out/"eval_dev.json", ev)
        return ev
    ds = dt.make_batches(rows, tok, device, "R2C")
    require(len(ds[0]) * dt.tr.HYPER["epochs"] == dt.EXPECTED_UPDATES and
            np.array_equal(ds[1].cpu().numpy(), [r["answer"] for r in rows]), "Training alignment mismatch")
    cfg = dt.configuration(args, net, info, ds[2])
    cfg["distillation"] = link
    cfg["hyperparameters"]["loss"] += "+0.2*teacher_CE"
    dt.tr.save_json(out/"config.json", cfg)
    meta = train(net, ds, valid, torch.as_tensor(soft, device=device), cfg, out)
    if args.smoke:
        before = dt.predict(net, valid, 1)[0].cpu()
        del net, lm
        gc.collect()
        torch.cuda.empty_cache()
        _, fresh = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
        loaded = dt.reload_model(Decision(fresh, "R2C").to(device), out/"best.pt")
        after = dt.predict(loaded, valid, 1)[0].cpu()
        require(torch.equal(before, after), "Smoke reload mismatch")
        meta.update(eval_budgets=[1], reload_max_diff=0., state_dict_keys_match=True)
    meta.update(checkpoint_sha256=sha(out/"best.pt"), config_sha256=sha(out/"config.json"))
    dt.tr.save_json(out/"train.json", meta)
    print(out, meta["updates"], "updates, epoch", meta["chosen"], "peak", meta["peak_gib"], flush=True)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-run")
    parser.add_argument("--cache-run", default="s5cache01")
    parser.add_argument("--arm", choices=["S5"], default="S5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro-scale", type=float, default=1.)
    parser.add_argument("--deterministic", action="store_true", default=True, help="Always enabled")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("cache", "smoke", "eval", "permute"):
        modes.add_argument("--"+mode, action="store_true")
    args = parser.parse_args()
    args.source_run = args.source_run or ("s501" if args.permute else "decision01")
    run(args)
