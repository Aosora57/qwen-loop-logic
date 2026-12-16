"""Paired-budget S3/S4 training with the unmodified E0 backbone and readout.

S3 borrows LoopFormer's stop-gradient teacher (arXiv:2602.11451, Algorithm 1)
but aligns two matched times with cosine distance. S4 uses online prediction KL
between two independent budgets, a project-specific alternative to the frozen
generated continuations in Learning from Recurrence (arXiv:2611.33468, App. C.3).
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

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import decision_train as dt
from attention_train import HYPER, _epoch_batches, _scheduler, save_json, save_state
from common import loss, score
import gpu_policy


ARMS = {name: dict(dt.ARMS["E0"], joint_budgets=budgets, selection_budget=budgets[-1])
        for names, budgets in ((("S3J", "S3C"), [2, 4]), (("S4J", "S4U", "S4A", "S4B", "S4C"), [1, 3]))
        for name in names}
TOKEN_LIMIT = {"S3": 1800, "S4": 2350}
AUX_WEIGHT, THRESHOLD, TEMPERATURE = 0.1, 0.8, 1.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def backbone(lm, arm):
    net = dt.Decision(lm, "E0")
    net.arm, net.spec = arm, ARMS[arm]
    return net


def provenance(device, spec):
    info = dt.provenance(device, spec)
    path = Path(__file__).resolve()
    info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = dt.tr.sha256_file(path)
    return info


def configuration(args, net, info, nt):
    cfg = dt.configuration(args, net, info, nt)
    lo, hi = cfg["joint_budgets"]
    cfg["hyperparameters"].update(
        budget_sampling=f"independent K{lo},K{hi}; mean loss",
        microbatch_token_budget=TOKEN_LIMIT[args.arm[:2]], aux_weight=AUX_WEIGHT,
        threshold=THRESHOLD, temperature=TEMPERATURE)
    return cfg


def trajectory(net, x, pos, k):
    """Take the decision token after the damped update at t=1/2 and t=1, before suffix."""
    require(k in (2, 4), "S3 expects K2 or K4")
    ends = pos[:, -1]
    rows = torch.arange(len(x), device=x.device)
    h, pe, rope = net.prefix(x)
    states = []
    for step in range(k):
        h = net.loop_step(h, pe, rope, ends, step, k)
        if step + 1 in (k//2, k):
            states.append(h[rows, ends].float())
    return net.decode(h, ends, pe, rope), torch.stack(states, dim=1)


def consistency(shallow, deep, arm):
    require(arm in ("S3J", "S3C"), "Invalid S3 arm")
    distance = (1. - F.cosine_similarity(shallow.float(), deep.detach().float(), dim=-1)).mean(1)
    active = torch.full_like(distance, float(arm == "S3C"))
    return AUX_WEIGHT * distance * active, dict(cosine_distance=distance, active_fraction=active)


def transfer(shallow, deep, gold, arm):
    """Unreduced KL(teacher || student). The teacher distribution and masks are detached."""
    require(arm in ARMS and arm.startswith("S4"), "Invalid S4 arm")
    z1, z3 = shallow.float() / TEMPERATURE, deep.float() / TEMPERATURE
    p1, p3 = z1.detach().softmax(1), z3.detach().softmax(1)
    confidence, pred1 = p1.max(1)
    right = pred1 == gold
    a = right & (confidence >= THRESHOLD)
    b = (~right) & (p3.argmax(1) == gold)
    forward = (a & (arm in ("S4A", "S4C"))) | (arm == "S4U")
    reverse = b & (arm in ("S4B", "S4C"))
    kl13 = F.kl_div(z3.log_softmax(1), p1, reduction="none").sum(1)
    kl31 = F.kl_div(z1.log_softmax(1), p3, reduction="none").sum(1)
    m13, m31 = kl13 * forward, kl31 * reverse
    return AUX_WEIGHT * (m13 + m31), dict(
        kl_1_to_3=kl13, kl_3_to_1=kl31, masked_kl_1_to_3=m13, masked_kl_3_to_1=m31,
        active_1_to_3=forward, active_3_to_1=reverse, eligible_a=a, eligible_b=b)


def objective(net, x, pos, gold):
    # No prefix sharing. Both endpoints, even on the control arms, feed one backward pass.
    if net.arm.startswith("S3"):
        z1, low = trajectory(net, x, pos, 2)
        z2, high = trajectory(net, x, pos, 4)
        aux, values = consistency(low, high, net.arm)
    else:
        z1, z2 = net(x, pos, 1), net(x, pos, 3)
        aux, values = transfer(z1, z2, gold, net.arm)
    base = 0.5 * (loss(z1, gold) + loss(z2, gold))
    values.update(base_loss=base, weighted_aux_loss=aux)
    return base + aux, values


def update(net, ds, batch, scale, state, scheduler):
    bs, y, _ = ds
    x, pos, ix = bs[batch]
    params, master, opt = state
    size = max(1, int(TOKEN_LIMIT[net.arm[:2]] * scale) // x.shape[1])
    opt.zero_grad(set_to_none=True)
    net.zero_grad(set_to_none=True)
    totals = {}
    for start in range(0, len(ix), size):
        sel = slice(start, start+size)
        with dt.autocast_ctx(x.device):
            per_item, values = objective(net, x[sel], pos[sel], y[ix[sel]])
            value = per_item.sum() / len(ix)
        require(math.isfinite(float(value.detach())), "Nonfinite transfer objective")
        value.backward()
        for key, vector in values.items():
            totals[key] = totals.get(key, 0.) + vector.detach().double().sum()
    with torch.no_grad():
        for p, f in zip(params, master, strict=True):
            require(p.grad is not None, "Disconnected parameter")
            f.grad = p.grad.float()
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(master, HYPER["grad_clip"], error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        dt.tr._copy_master_weights(net, params, master)
        opt.zero_grad(set_to_none=True)
    return totals, float(norm)


def run_epochs(net, train_ds, dev_ds, cfg, out):
    bs, y, nt = train_ds
    device, seed, smoke = y.device, cfg["seed"], cfg["smoke"]
    scale, selection = cfg["hyperparameters"]["micro_scale"], cfg["selection_budget"]
    ks = cfg["joint_budgets"]
    state = dt.training_state(net, device)
    scheduled = min(len(bs), 2) if smoke else len(bs)*HYPER["epochs"]
    scheduler = _scheduler(state[-1], scheduled)
    rng, budgets = random.Random(seed), random.Random(2026 + seed)
    best, chosen, history = (-1, -math.inf), None, []
    elapsed, updates = 0., 0
    dt.sync(device, reset=True)
    for ep in range(1, (1 if smoke else HYPER["epochs"]) + 1):
        net.train()
        order = _epoch_batches(len(bs), rng, budgets)
        if smoke:
            order = order[:scheduled]
        hist, sums = [0]*5, {}
        rows = layer_tokens = 0
        dt.sync(device)
        started = time.perf_counter()
        for j, (b, _) in enumerate(order):
            totals, grad = update(net, train_ds, b, scale, state, scheduler)
            for key, value in totals.items():
                sums[key] = sums.get(key, 0.) + value
            rows += len(bs[b][2])
            updates += 1
            for k in ks:
                hist[k] += 1
                layer_tokens += bs[b][0].numel() * (18+10*k)
            if smoke or j in (0, 9, len(order)-1) or j % 80 == 79:
                loss_so_far = (sums["base_loss"] + sums["weighted_aux_loss"]) / rows
                print("update", updates, "batch", b, "K", ks, "loss", float(loss_so_far),
                      "grad", grad, "peak", dt.peak(device), flush=True)
        dt.sync(device)
        seconds = time.perf_counter() - started
        elapsed += seconds
        aux = {key: float(value) / rows for key, value in sums.items()}
        require(all(math.isfinite(v) for v in aux.values()), "Nonfinite auxiliary statistic")
        record = dict(epoch=ep, budget_hist=hist, layer_tokens=layer_tokens, aux=dict(n=rows, **aux),
                      loss=aux["base_loss"] + aux["weighted_aux_loss"], seconds=round(seconds,3),
                      peak=dt.peak(device))
        if smoke:
            save_state(net, out/"best.pt")
        else:
            dev = score(dt.predict(net, dev_ds, selection)[0], dev_ds[1])
            rank = (dev["correct"], -dev["nll"])
            record.update(dev=dev, selected=rank > best)
            if rank > best:
                best, chosen = rank, ep
                save_state(net, out/"best.pt")
        history.append(record)
        print("epoch", record, flush=True)
    require(updates == scheduled, "Incomplete schedule")
    return dict(**{key: cfg[key] for key in ("run_id", "seed", "arm", "smoke", "short", "gate_path",
                "params", "new_params", "base_params", "head", "deterministic")},
                updates=updates, train_tokens=nt, layer_tokens=sum(r["layer_tokens"] for r in history),
                selection_k=selection, chosen=chosen, history=history, micro_scale=scale,
                total_seconds=round(elapsed, 3), peak_gib=dt.peak(device), device=str(device),
                new_param_delta={}, new_param_grads={})


def run(args):
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(args.deterministic)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(args.cpu)
    if not args.cpu:
        require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected a single CUDA GPU")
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
    net = backbone(lm, args.arm).to(device)
    if args.eval:
        meta = dt.evaluate(args, out, info, net, dev, valid)
        meta.update(train_sha256=dt.tr.sha256_file(out/"train.json"), dev_sha256=dt.tr.sha256_file(out/"dev.npz"))
        save_json(out/"eval_dev.json", meta)
        return meta
    dataset = dt.make_batches(train, tok, device)
    require(len(dataset[0])*HYPER["epochs"] == dt.EXPECTED_UPDATES, "Expected original training schedule")
    cfg = configuration(args, net, info, dataset[2])
    save_json(out/"config.json", cfg)
    meta = run_epochs(net, dataset, valid, cfg, out)
    if args.smoke:
        ks = cfg["budgets"]
        before = [dt.predict(net, valid, k)[0].cpu() for k in ks]
        del net, lm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
        loaded = dt.reload_model(backbone(lm, args.arm).to(device), out/"best.pt")
        after = [dt.predict(loaded, valid, k)[0].cpu() for k in ks]
        require(all(torch.equal(a,b) for a,b in zip(before, after, strict=True)), "Reload logits changed")
        meta.update(eval_budgets=ks, reload_max_diff=0., state_dict_keys_match=True)
    meta.update(checkpoint_sha256=dt.tr.sha256_file(out/"best.pt"),
                config_sha256=dt.tr.sha256_file(out/"config.json"))
    save_json(out/"train.json", meta)
    print("done", args.arm, "updates", meta["updates"], "peak", meta["peak_gib"],
          "seconds", meta["total_seconds"], "chosen", meta["chosen"], flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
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
