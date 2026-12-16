"""Decision experiments. Run once per arm for --smoke, training (default), then --eval (dev)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

if __name__ == "__main__" and "--deterministic" in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn

EXPECTED_UPDATES = 801
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention.decision import ARMS, WIDTH, Decision, make_batches, objective
import attention_train as tr
from attention_eval import _check_provenance, _evaluation_path
from attention_model import autocast_ctx, load_tokenizer_and_model, select_device
from attention_report import index_rows, validate_score_arrays
from common import score


def provenance(device, spec):
    info = tr.provenance(device, tr.MODEL_DIR, "P0")
    info["precision"].update(deterministic=torch.are_deterministic_algorithms_enabled(),
                             cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    files = ["decision.py", "decision_train.py"] + (["tree.py"] if spec["tree"] else [])
    for name in files:
        path = HERE / name
        info["source_sha256"][str(path.relative_to(tr.ROOT))] = tr.sha256_file(path)
    info["precision"]["readout"] = "float32"
    return info


def training_state(net, device):
    params = [p for p in net.parameters() if p.requires_grad]
    if len(params) != len(list(net.parameters())):
        raise ValueError("Expected full fine-tuning")
    master = [nn.Parameter(p.detach().float().clone()) for p in params]
    opt = torch.optim.AdamW(master, lr=tr.HYPER["lr"], weight_decay=tr.HYPER["weight_decay"],
                            betas=(0.9, 0.999), eps=1e-8, fused=device.type == "cuda")
    return params, master, opt


def configuration(args, net, info, nt):
    spec = net.spec
    base = sum(p.numel() for p in net.base.parameters())
    extra = sum(p.numel() for p in net.parameters()) - base
    expected = 0 if net.head is None else 2 * net.hidden_size * WIDTH + int(spec["head"] != "dot")
    if expected != extra:
        raise ValueError("Unexpected readout parameter count")
    policy = ("independent K1,K3; mean loss" if spec["joint_budgets"] else
              "uniform 1..4 for partition, execute K=1" if net.single else "uniform 1..4 per batch")
    hp = dict(tr.HYPER, micro_scale=args.micro_scale, microbatch_token_budget=tr.MICRO_TOKEN_BUDGET,
              optimizer_fused=info["environment"]["device"] == "cuda", budget_sampling=policy)
    if spec["ranking_weight"]:
        hp["loss"] += "+0.1*softplus(max_wrong-gold)"
    return dict(run_id=args.run_id, arm=args.arm, seed=args.seed, smoke=args.smoke, short=False,
                deterministic=args.deterministic,
                gate_path="P0", mode=spec["tree"] or "causal", arm_spec=spec, **spec,
                params=base + extra, base_params=base, new_params=extra, tied_embeddings=True,
                new_param_names=tr._new_param_names(net), trainable_tensors=len(list(net.parameters())),
                projection_width=WIDTH if net.head else None, hyperparameters=hp,
                data=dict(train=12126, dev=1562, test=1594, train_tokens=nt,
                          manifest=info["data_manifest"]),
                **{k: v for k, v in info.items() if k != "data_manifest"})


def update(net, ds, batch, budget, scale, state, scheduler):
    """Accumulate each full endpoint independently. Clip and step just once per original batch."""
    bs, y, _ = ds
    params, master, opt = state
    x, pos, ix = bs[batch]
    ks = net.spec["joint_budgets"] or [1 if net.single else budget]
    if net.head is None and not net.spec["ranking_weight"] and len(ks) == 1:
        size = tr._micro_size(x, budget, scale)
        val, grad, _ = tr._micro_update(net, bs, y, batch, ks[0], budget, size, x.device,
                                        params, master, opt, scheduler)
        return val, grad, {}, ks
    net.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for k in ks:
        size = tr._micro_size(x, k if len(ks) > 1 else budget, scale)
        for start in range(0, len(ix), size):
            sel = slice(start, start + size)
            with autocast_ctx(x.device):
                z = net(x[sel], pos[sel], k)
                val = objective(z, y[ix[sel]], net.spec["ranking_weight"]).sum() / (len(ix) * len(ks))
            value = float(val.detach())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite loss")
            val.backward()
            total += value * len(ix)
    grads = {name: float(p.grad.abs().max()) if p.grad is not None else 0.
             for name, p in net.named_parameters() if name.startswith("head.")}
    with torch.no_grad():
        for p, f in zip(params, master, strict=True):
            if p.grad is None:
                raise RuntimeError("Disconnected trainable parameter")
            f.grad = p.grad.float()
            p.grad = None
    grad = torch.nn.utils.clip_grad_norm_(master, tr.HYPER["grad_clip"], error_if_nonfinite=True)
    opt.step()
    scheduler.step()
    # Separate FP32 head from BF16 base during foreach writes.
    with torch.no_grad():
        for dtype in {p.dtype for p in params}:
            pairs = [(p, f) for p, f in zip(params, master, strict=True) if p.dtype == dtype]
            torch._foreach_copy_(*zip(*pairs))
    opt.zero_grad(set_to_none=True)
    return total, float(grad), grads, ks


def sync(device, reset=False):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if reset:
            torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    return round(torch.cuda.max_memory_allocated(device) / 2**30, 3) if device.type == "cuda" else 0.


@torch.no_grad()
def predict(net, ds, k, timed=False):
    bs, y, _ = ds
    device = y.device
    net.eval()
    if timed:
        with autocast_ctx(device):
            net(*bs[0][:2], k)
        sync(device, reset=True)
    start = time.perf_counter()
    scores = torch.empty(len(y), 4, device=device)
    with autocast_ctx(device):
        for x, pos, ix in bs:
            z = net(x, pos, k)
            if timed and not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite dev logits")
            scores[ix] = z.float()
    sync(device)
    seconds = time.perf_counter() - start
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite logits")
    return scores, dict(seconds=round(seconds, 4), ms_per_sample=round(1000 * seconds / len(y), 4),
                        peak_gib=peak(device), batch_count=len(bs))


def reload_model(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.equal(state["base.model.embed_tokens.weight"], state["base.lm_head.weight"]):
        raise ValueError("Saved embedding and LM head differ")
    net.load_state_dict(state, strict=True)
    net.check_tied()
    return net.eval()


def run_epochs(net, train_ds, dev_ds, cfg, out):
    bs, y, nt = train_ds
    device, seed, smoke = y.device, cfg["seed"], cfg["smoke"]
    scale, select_k = cfg["hyperparameters"]["micro_scale"], cfg["selection_budget"]
    state = training_state(net, device)
    scheduled = 2 if smoke else len(bs) * tr.HYPER["epochs"]
    scheduler = tr._scheduler(state[-1], scheduled)
    rng, budget_rng = random.Random(seed), random.Random(2026 + seed)
    initial = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith("head.")}
    grads = {}
    best, history, chosen = (-1, -math.inf), [], None
    updates = elapsed = 0
    sync(device, reset=True)
    for ep in range(1, (1 if smoke else tr.HYPER["epochs"]) + 1):
        net.train()
        batches = tr._epoch_batches(len(bs), rng, budget_rng)
        if smoke:
            batches = [(batches[0][0], 1), (batches[1][0], 4)]
        hist = [0] * 5
        num = rows = layer_tokens = 0
        sync(device)
        started = time.perf_counter()
        for j, (b, budget) in enumerate(batches):
            val, grad, head_grads, ks = update(net, train_ds, b, budget, scale, state, scheduler)
            updates += 1
            for name, g in head_grads.items():
                grads[name] = max(grads.get(name, 0.), g)
            for k in ks:
                hist[k] += 1
                layer_tokens += bs[b][0].numel() * (28 + 10 * (k - 1))
            rows += len(bs[b][2])
            num += val
            if smoke or j in (0, 9, len(batches) - 1) or j % 80 == 79:
                print("update", updates, "batch", b, "budget", budget, "K", ks,
                      "loss", round(num / rows, 5), "grad", round(grad, 4), "peak", peak(device), flush=True)
        sync(device)
        seconds = time.perf_counter() - started
        elapsed += seconds
        record = dict(epoch=ep, budget_hist=hist, layer_tokens=layer_tokens, loss=num / rows,
                      seconds=round(seconds, 3), peak=peak(device))
        if smoke:
            tr.save_state(net, out / "best.pt")
        else:
            dev = score(predict(net, dev_ds, select_k)[0], dev_ds[1])
            rank = dev["correct"], -dev["nll"]
            record.update(dev=dev, selected=rank > best)
            if rank > best:
                best, chosen = rank, ep
                tr.save_state(net, out / "best.pt")
        history.append(record)
        print("epoch", record, flush=True)
    delta = {n: float((p.detach() - initial[n]).abs().max())
             for n, p in net.named_parameters() if n in initial}
    if any(not (math.isfinite(d) and d > 0 and grads.get(n, 0) > 0) for n, d in delta.items()):
        raise FloatingPointError(f"Missing readout gradient/update: {grads}, {delta}")
    if updates != scheduled:
        raise ValueError("Incomplete training schedule")
    return dict(**{k: cfg[k] for k in ("run_id", "seed", "arm", "smoke", "short", "gate_path",
                                      "params", "new_params", "base_params", "head")},
                updates=updates, train_tokens=nt, layer_tokens=sum(r["layer_tokens"] for r in history),
                selection_k=select_k, chosen=chosen, history=history, micro_scale=scale,
                total_seconds=round(elapsed, 3), peak_gib=peak(device), device=str(device),
                new_param_delta=delta, new_param_grads=grads)


def check_dev(rows):
    expected = index_rows("dev")
    if [(str(r["example_id"]), r["answer"]) for r in rows] != [(r["example_id"], r["answer"]) for r in expected]:
        raise ValueError("dev index mismatch")
    return expected


@torch.no_grad()
def evaluate(args, out, info, net, rows, ds):
    cfg = json.loads((out / "config.json").read_text(encoding="utf8"))
    required = dict(run_id=args.run_id, arm=args.arm, seed=args.seed, deterministic=args.deterministic,
                    smoke=False, short=False, **net.spec)
    if any(cfg.get(k) != v for k, v in required.items()):
        raise ValueError("Evaluation configuration mismatch or smoke checkpoint")
    _check_provenance(cfg, info)
    if _evaluation_path(cfg, out) != "P0":
        raise ValueError("Unexpected gate path")
    if (out / "dev.npz").exists() or (out / "eval_dev.json").exists():
        raise FileExistsError(f"Development scores already exist in {out}")
    expected = check_dev(rows)
    reload_model(net, out / "best.pt")
    logits, latency = [], {}
    for k in net.spec["budgets"]:
        z, latency[str(k)] = predict(net, ds, k, timed=True)
        logits.append(z.cpu().numpy())
        print(args.arm, k, score(z, ds[1]), latency[str(k)], flush=True)
    arr = np.stack(logits, axis=1)
    ids = np.array([str(r["example_id"]) for r in rows])
    gold = ds[1].cpu().numpy()
    validate_score_arrays(ids, gold, arr, expected, net.spec["budgets"])
    with (out / "dev.npz").open("xb") as fp:
        np.savez_compressed(fp, logits=arr, ids=ids, gold=gold)
    meta = {k: cfg[k] for k in ("run_id", "arm", "seed", "budgets", "head", "tree", "params",
                                 "new_params", "deterministic", "source_sha256", "model_sha256", "precision")}
    meta.update(split="dev", n=len(rows), device=str(ds[1].device), environment=info["environment"],
                latency=latency, peak_gib=max(t["peak_gib"] for t in latency.values()),
                seconds_total=sum(t["seconds"] for t in latency.values()),
                checkpoint_sha256=tr.sha256_file(out / "best.pt"), config_sha256=tr.sha256_file(out / "config.json"),
                eval_index_sha256=tr.sha256_file(tr.EVAL_INDEX),
                validation=dict(ids_match=True, gold_match=True, budget_order=cfg["budgets"], finite=True))
    tr.save_json(out / "eval_dev.json", meta)
    return meta


def run(args):
    spec = ARMS[args.arm]
    out = tr.run_dir(args.run_id, args.arm, args.seed)
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(args.deterministic)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = select_device(args.cpu)
    if device.type != "cuda" and not args.cpu:
        raise RuntimeError("No CUDA device. Use --cpu for explicit CPU checks.")
    if device.type == "cuda":
        gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        if args.micro_scale > (0.25 if gib < 20 else 0.5 if gib < 26 else 1.0):
            raise ValueError("Reduce --micro-scale for all matched arms")
    if not 0 < args.micro_scale <= 1:
        raise ValueError("Expected 0 < --micro-scale <= 1")
    if not args.eval:
        out.mkdir(parents=True, exist_ok=False)
    info = provenance(device, spec)
    tok, lm = load_tokenizer_and_model(tr.MODEL_DIR, device)
    train, dev, _ = tr.load_chinese_splits()
    check_dev(dev)
    valid = make_batches(dev, tok, device, spec["tree"])
    net = Decision(lm, args.arm).to(device)
    if args.eval:
        return evaluate(args, out, info, net, dev, valid)
    dataset = make_batches(train, tok, device, spec["tree"])
    if len(dataset[0]) * tr.HYPER["epochs"] != EXPECTED_UPDATES:
        raise ValueError("Original 801-update batching required")
    cfg = configuration(args, net, info, dataset[2])
    tr.save_json(out / "config.json", cfg)
    meta = run_epochs(net, dataset, valid, cfg, out)
    if args.smoke:
        ks = [1] if net.single else [1, 4]
        before = [predict(net, valid, k)[0].cpu() for k in ks]
        del net, lm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _, fresh = load_tokenizer_and_model(tr.MODEL_DIR, device)
        loaded = reload_model(Decision(fresh, args.arm).to(device), out / "best.pt")
        diff = max(float((z - predict(loaded, valid, k)[0].cpu()).abs().max())
                   for z, k in zip(before, ks, strict=True))
        if not math.isfinite(diff) or diff > 0.01:
            raise ValueError(f"Reload mismatch {diff}")
        meta.update(eval_budgets=ks, reload_max_diff=diff, state_dict_keys_match=True)
    meta.update(checkpoint_sha256=tr.sha256_file(out / "best.pt"),
                config_sha256=tr.sha256_file(out / "config.json"), deterministic=args.deterministic)
    tr.save_json(out / "train.json", meta)
    print("done", args.arm, "updates", meta["updates"], "peak", meta["peak_gib"],
          "seconds", meta["total_seconds"], "chosen", meta["chosen"], flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro-scale", type=float, default=1.0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--cpu", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--eval", action="store_true", help="Independent dev-only evaluation")
    run(p.parse_args())


if __name__ == "__main__":
    main()
