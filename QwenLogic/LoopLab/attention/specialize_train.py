"""Train and evaluate round-specific or shared Q/V corrections on the E0 schedule.

S1A parameters are stacked across slots. Unused slots receive zero task gradient
but AdamW still applies weight decay and any existing momentum. S1S sums gradient
contributions across active rounds. Both use a single joint clipping operation.
"""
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
from attention import decision_train as dt
from attention.specialize import ARMS, Specialized
from attention_train import HYPER, _epoch_batches, _micro_size, _scheduler, save_json, save_state
from common import loss, score
import gpu_policy

BASE_PARAMS = 596049920
EXTRA_PARAMS = 819200
ADAPTER_LR = 1e-4
NAMES = ("adapter_q_A", "adapter_q_B", "adapter_v_A", "adapter_v_B")
INTERVENTIONS = ("repeat", "off", "first", "last", "swap23", "reverse", "drop1", "drop2", "drop3", "mean")
SMOKE_K = (1, 4, 4)
POLICY = "stacked_zero_grad_adamw"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def provenance(device, spec):
    info = dt.provenance(device, spec)
    for name in ("specialize.py", "specialize_train.py"):
        path = HERE / name
        info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = dt.tr.sha256_file(path)
    info["precision"]["adapter"] = "float32"
    return info


def configuration(args, net, info, nt):
    spec = ARMS[args.arm]
    base = sum(p.numel() for p in net.base.parameters())
    extra = sum(p.numel() for p in net.parameters()) - base
    require(set(dt.tr._new_param_names(net)) == set(NAMES), "Unexpected new parameters")
    slots, rank = spec["slots"], spec["rank"]
    expected = 0
    for proj in ("q", "v"):
        a, b = getattr(net, f"adapter_{proj}_A"), getattr(net, f"adapter_{proj}_B")
        out_dim, in_dim = getattr(net.base.model.layers[9].self_attn, proj+"_proj").weight.shape
        require(a.shape == (10, slots, rank, in_dim) and b.shape == (10, slots, out_dim, rank)
                and a.dtype == b.dtype == torch.float32, "Invalid Q/V adapter")
        expected += 10 * slots * rank * (in_dim + out_dim)
    require(extra == expected, "Unexpected adapter size")
    hp = dict(HYPER, micro_scale=args.micro_scale, microbatch_token_budget=dt.tr.MICRO_TOKEN_BUDGET,
              optimizer_fused=info["environment"]["device"] == "cuda",
              budget_sampling="uniform 1..4 per batch", adapter_lr=ADAPTER_LR)
    return dict(run_id=args.run_id, arm=args.arm, seed=args.seed, smoke=args.smoke, short=False,
                deterministic=args.deterministic, gate_path="P0", mode="causal", arm_spec=spec, **spec,
                params=base+extra, base_params=base, new_params=extra, tied_embeddings=True,
                new_param_names=dt.tr._new_param_names(net), trainable_tensors=len(list(net.parameters())),
                projection_width=None, hyperparameters=hp, inactive_policy=POLICY,
                data=dict(train=12126, dev=1562, test=1594, train_tokens=nt, manifest=info["data_manifest"]),
                **{key: value for key, value in info.items() if key != "data_manifest"})


def training_state(net, device):
    params, master, opt = dt.training_state(net, device)
    identities = {id(getattr(net, name)) for name in NAMES}
    adapter = [f for p, f in zip(params, master, strict=True) if id(p) in identities]
    base = [f for p, f in zip(params, master, strict=True) if id(p) not in identities]
    require(len(adapter) == len(NAMES) and len(base) > 0, "Invalid optimizer groups")
    opt.param_groups[0]["params"] = base
    opt.add_param_group(dict(params=adapter, lr=ADAPTER_LR))
    return params, master, opt


def slot_max(tensor):
    return tensor.detach().abs().amax(dim=(0, 2, 3))


@torch.no_grad()
def correction_norms(net):
    # ||BA||_F² = tr((B^T B)(A A^T)). Sum over ten layers separately for Q and V.
    squared = {}
    for proj in ("q", "v"):
        a, b = getattr(net, f"adapter_{proj}_A"), getattr(net, f"adapter_{proj}_B")
        sq = ((b.mT @ b) * (a @ a.mT)).sum(dim=(0, 2, 3))
        squared[proj] = sq.clamp_min(0) * net.spec["adapter_scale"]**2
    return dict(slot_projection_norm={p: val.sqrt().tolist() for p, val in squared.items()},
                slot_correction_norm=(squared["q"] + squared["v"]).sqrt().tolist())


def update(net, ds, batch, k, scale, state, scheduler):
    bs, y, _ = ds
    x, positions, ix = bs[batch]
    size = _micro_size(x, k, scale)
    params, master, opt = state
    net.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    total = 0.
    for start in range(0, len(ix), size):
        sel = slice(start, start+size)
        with dt.autocast_ctx(x.device):
            z = net(x[sel], positions[sel], k)
            val = loss(z, y[ix[sel]]).sum() / len(ix)
        value = float(val.detach())
        require(math.isfinite(value), "Nonfinite loss")
        val.backward()
        total += value * len(ix)
    with torch.no_grad():
        grads = {name: slot_max(getattr(net, name).grad) for name in NAMES}
        for p, f in zip(params, master, strict=True):
            require(p.grad is not None, "Disconnected parameter")
            f.grad = p.grad.float()
            p.grad = None
        grad = torch.nn.utils.clip_grad_norm_(master, HYPER["grad_clip"], error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        # Avoid mixed FP32/BF16 foreach writes, including when the first tensor is FP32.
        for dtype in {p.dtype for p in params}:
            pairs = [(p, f) for p, f in zip(params, master, strict=True) if p.dtype == dtype]
            torch._foreach_copy_(*zip(*pairs))
        opt.zero_grad(set_to_none=True)
    return total, float(grad), grads


@torch.no_grad()
def probe(net, ds):
    x, pos, _ = ds[0][0]
    net.eval()
    with dt.autocast_ctx(x.device):
        return {k: net(x, pos, k).float().cpu() for k in range(1, 5)}


def exact(before, after):
    error = max(float((before[k] - after[k]).abs().max()) for k in before)
    require(all(torch.equal(before[k], after[k]) for k in before), f"Probe logits mismatch: {error}")
    return error


def run_epochs(net, train_ds, dev_ds, cfg, out):
    bs, y, nt = train_ds
    seed, smoke = cfg["seed"], cfg["smoke"]
    device, scale = y.device, cfg["hyperparameters"]["micro_scale"]
    initial_gap = exact(probe(net, dev_ds), probe(dt.Decision(net.base, "E0"), dev_ds)) if smoke else None
    state = training_state(net, device)
    total = len(SMOKE_K) if smoke else len(bs) * HYPER["epochs"]
    scheduler = _scheduler(state[-1], total)
    rng, budget_rng = random.Random(seed), random.Random(2026 + seed)
    initial = {name: getattr(net, name).detach().clone() for name in NAMES}
    grads = {name: torch.zeros(net.spec["slots"], device=device) for name in NAMES}
    best, chosen, history = (-1, -math.inf), None, []
    updates, elapsed = 0, 0.
    dt.sync(device, reset=True)
    for ep in range(1, (1 if smoke else HYPER["epochs"])+1):
        net.train()
        order = _epoch_batches(len(bs), rng, budget_rng)
        if smoke:
            order = [(order[j % len(order)][0], k) for j, k in enumerate(SMOKE_K)]
        hist = [0]*5
        rows = layer_tokens = 0
        num = 0.
        dt.sync(device)
        started = time.perf_counter()
        for j, (batch, k) in enumerate(order):
            val, grad, step_grads = update(net, train_ds, batch, k, scale, state, scheduler)
            updates += 1
            for name in NAMES:
                grads[name] = torch.maximum(grads[name], step_grads[name])
            hist[k] += 1
            rows += len(bs[batch][2])
            num += val
            layer_tokens += bs[batch][0].numel() * (28+10*(k-1))
            if smoke or j in (0, 9, len(order)-1) or j % 80 == 79:
                print("update", updates, "batch", batch, "K", k, "loss", num/rows,
                      "grad", grad, "peak", dt.peak(device), flush=True)
        dt.sync(device)
        seconds = time.perf_counter() - started
        elapsed += seconds
        record = dict(epoch=ep, budget_hist=hist, round_exposures=[sum(hist[i:]) for i in range(1, 5)],
                      layer_tokens=layer_tokens, loss=num/rows, seconds=round(seconds, 3), peak=dt.peak(device),
                      **correction_norms(net))
        if smoke:
            save_state(net, out/"best.pt")
        else:
            dev = score(dt.predict(net, dev_ds, 3)[0], dev_ds[1])
            rank = dev["correct"], -dev["nll"]
            record.update(dev=dev, selected=rank > best)
            if rank > best:
                best, chosen = rank, ep
                save_state(net, out/"best.pt")
        history.append(record)
        print("epoch", record, flush=True)
    delta = {name: slot_max(getattr(net, name).detach()-initial[name]).tolist() for name in NAMES}
    gradients = {name: grads[name].tolist() for name in NAMES}
    norms = history[-1]["slot_correction_norm"]
    require(updates == total and all(0 < v < math.inf for vec in
            [*delta.values(), *gradients.values(), *history[-1]["slot_projection_norm"].values(), norms] for v in vec), "Missing adapter update or gradient")
    return dict(**{key: cfg[key] for key in ("run_id", "seed", "arm", "smoke", "short", "gate_path",
                "params", "new_params", "base_params", "head", "deterministic")},
                updates=updates, train_tokens=nt, selection_k=3, chosen=chosen, history=history,
                micro_scale=scale, total_seconds=round(elapsed, 3), peak_gib=dt.peak(device), device=str(device),
                layer_tokens=sum(r["layer_tokens"] for r in history),
                round_exposures=[sum(r["round_exposures"][i] for r in history) for i in range(4)],
                slot_grad_max=gradients, slot_delta_max=delta, **correction_norms(net),
                new_param_delta={key: max(v) for key,v in delta.items()},
                new_param_grads={key: max(v) for key,v in gradients.items()},
                adapter_macs_per_token_round=cfg["new_params"] // net.spec["slots"],
                initial_e0_max_diff=initial_gap)


@torch.no_grad()
def evaluate(args, out, info, net, rows, ds):
    path = out/"interventions.npz"
    if any((out/name).exists() for name in ("dev.npz", "eval_dev.json", path.name)):
        raise FileExistsError(f"Existing evaluation: {out}")
    # Native evaluator verifies training/config/checkpoint checksums, loads the
    # selected epoch strictly and measures each of the four budgets separately.
    meta = dt.evaluate(args, out, info, net, rows, ds)
    with np.load(out/"dev.npz", allow_pickle=False) as archive:
        ids, gold, original = archive["ids"], archive["gold"], archive["logits"][:, 2]
    variants = list(INTERVENTIONS if args.arm == "S1A" else INTERVENTIONS[:2])
    scores = {}
    for name in variants:
        with net.intervention("normal" if name == "repeat" else name):
            scores[name] = dt.predict(net, ds, 3)[0].cpu().numpy()
        diff = float(np.abs(scores[name] - original).max())
        print("K3", name, "max_abs_logit_change", diff, flush=True)
        if name == "repeat":
            require(np.array_equal(scores[name], original), "K3 repeat changed logits")
    with path.open("xb") as fp:
        np.savez_compressed(fp, ids=ids, gold=gold, **scores)
    meta.update(interventions=variants, repeat_exact=True, **correction_norms(net),
                interventions_sha256=dt.tr.sha256_file(path),
                train_sha256=dt.tr.sha256_file(out/"train.json"),
                dev_sha256=dt.tr.sha256_file(out/"dev.npz"))
    save_json(out/"eval_dev.json", meta)
    return meta


def run(args):
    if args.arm == "E0":
        return dt.run(args)
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(args.deterministic)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(args.cpu)
    if not args.cpu:
        require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA GPU")
        gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        require(args.micro_scale <= (0.25 if gib < 20 else 0.5 if gib < 26 else 1.),
                "Reduce --micro-scale for all matched arms")
    out = dt.tr.run_dir(args.run_id, args.arm, args.seed)
    require(out.resolve() == out, "Refusing symlinked output")
    if not args.eval:
        out.mkdir(parents=True, exist_ok=False)
    info = provenance(device, ARMS[args.arm])
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    train, dev, _ = dt.tr.load_chinese_splits()
    dt.check_dev(dev)
    valid = dt.make_batches(dev, tok, device)
    net = Specialized(lm, args.arm).to(device)
    require(sum(p.numel() for p in net.parameters()) == BASE_PARAMS + EXTRA_PARAMS,
            "Unexpected backbone or adapter parameter count")
    if args.eval:
        return evaluate(args, out, info, net, dev, valid)
    dataset = dt.make_batches(train, tok, device)
    require(len(dataset[0])*HYPER["epochs"] == dt.EXPECTED_UPDATES, "Expected 801 updates")
    cfg = configuration(args, net, info, dataset[2])
    require(cfg["new_params"] == EXTRA_PARAMS, "Unexpected adapter size")
    save_json(out/"config.json", cfg)
    meta = run_epochs(net, dataset, valid, cfg, out)
    if args.smoke:
        before = probe(net, valid)
        del net, lm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
        loaded = dt.reload_model(Specialized(lm, args.arm).to(device), out/"best.pt")
        after = probe(loaded, valid)
        with loaded.intervention("off"):
            disabled = probe(loaded, valid)
        meta.update(eval_budgets=list(before), reload_max_diff=exact(before, after),
                    state_dict_keys_match=True, probe_split="first_dev_batch",
                    off_max_diff={str(k): float((after[k]-disabled[k]).abs().max()) for k in before})
    meta.update(checkpoint_sha256=dt.tr.sha256_file(out/"best.pt"),
                config_sha256=dt.tr.sha256_file(out/"config.json"))
    save_json(out/"train.json", meta)
    print("done", args.arm, "updates", meta["updates"], "peak", meta["peak_gib"],
          "seconds", meta["total_seconds"], "chosen", meta["chosen"], flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", required=True, choices=["E0", *ARMS])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro-scale", type=float, default=1.)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--cpu", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--eval", action="store_true")
    args = p.parse_args()
    if not args.cpu and not getattr(gpu_policy.select, "active", False):
        p.error("Use RecurStudy/run_on_card.py")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id) or args.run_id == "reference":
        p.error("Invalid run ID")
    if not 0 <= args.seed < 2**32 or not 0 < args.micro_scale <= 1:
        p.error("Invalid seed or micro-scale")
    run(args)


if __name__ == "__main__":
    main()
