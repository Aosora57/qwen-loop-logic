"""Replay frozen pilot01 E6/E7 s42 gates at K=3, using run_on_card.py.

Run --split train first (64 fixed examples, no accuracy), then --split dev.
Only the train probe instruments layers. Timed passes never use diagnostic hooks.
"""
from collections import defaultdict
from contextlib import ExitStack
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervene
from intervene import K, LAYERS, model, require, train

SOURCE = "pilot01"
SEED = 42


def get_inputs(folder, arm, split):
    cfg, rows, gold, original, hashes = intervene.inputs(folder, arm, SEED, SOURCE)
    require(cfg.get("gate_path", "P0") == "P0", "Expected legacy P0 training")
    if split == "train":
        # corpus.load removes overlaps with held-out stems before forming train.
        for record in cfg["data"]["manifest"]["files"]:
            name = record["file"]
            hashes[name] = train.sha256_file(train.DATA_DIR / name)
            require(record["ok"] and hashes[name] == record["actual_sha256"] == record["expected_sha256"],
                    f"Corpus checksum mismatch: {name}")
        rows, dev, _ = intervene.corpus.load()
        require(len(rows) == cfg["data"]["train"] and len(dev) == len(gold), "Corpus size mismatch")
        rows = rows[:64]
        gold = np.array([r["answer"] for r in rows])
        original = None
    return cfg, rows, gold, original, hashes


def differences(a, b):
    """Sufficient statistics, summed over batches before computing ratios."""
    d = a.float() - b.float()
    changed = d != 0
    return dict(tokens=d.shape[0], elements=d.numel(), changed=changed.sum(),
                changed_tokens=changed.any(-1).sum(), norm2=b.float().square().sum(),
                diff2=d.square().sum())


def alignment(a, ref):
    return dict(dot=(a * ref).sum(dtype=torch.float64), norm2=a.square().sum(dtype=torch.float64),
                ref2=ref.square().sum(dtype=torch.float64),
                error2=(a - ref).square().sum(dtype=torch.float64))


def summarize(t):
    if "tokens" in t:
        return dict(tokens=int(t["tokens"]), token_fraction=t["changed_tokens"] / t["tokens"],
                    element_fraction=t["changed"] / t["elements"],
                    relative_l2=math.sqrt(t["diff2"] / t["norm2"]) if t["norm2"] else None)
    denom = math.sqrt(t["norm2"] * t["ref2"])
    return dict(cosine=t["dot"] / denom if denom else None,
                relative_l2_error=math.sqrt(t["error2"] / t["ref2"]) if t["ref2"] else None)


@torch.no_grad()
def layer_stats(x, residual, module, gate, valid):
    """Keep original GEMM shapes, exclude right padding only from reductions."""
    require(x.dtype == residual.dtype == module.weight.dtype == torch.bfloat16 and
            gate.dtype == torch.float32, "Unexpected layer precision")
    w, b = module.weight, module.bias
    ones = torch.ones_like(gate)
    heads = x.view(*x.shape[:2], len(gate), -1)
    scale = gate.view(1, 1, -1, 1)
    scaled = (heads.float() * scale).reshape_as(x)
    delta = (heads.float() * (scale - 1)).reshape_as(x)
    # Compare the isolated increment before the final output cast as well as
    # the observable learned-minus-one difference after the cast.
    with torch.autocast(x.device.type, enabled=False):
        fp_delta = F.linear(delta, w.float())[valid]
        bf_delta = F.linear(delta.bfloat16(), w)[valid].float()
        bias = b.float() if b is not None else None
        fp_ref = (F.linear(scaled, w.float(), bias)[valid] -
                  F.linear(x.float(), w.float(), bias)[valid])
    out = {}
    for path in ("P2", "P0", "P1", "P3", "P3BF"):
        def project(g):
            return model.gate_project(x, w, b, g, path)[valid]
        learned, unit = project(gate), project(ones)
        change = learned.float() - unit.float()
        if path == "P2":
            reference = change
        if path == "P0":
            actual = (heads * scale.bfloat16()).reshape_as(x)
        elif path == "P1":
            actual = scaled.bfloat16()
        elif path == "P3BF":
            # Equivalent effective pre-projection input, including branch rounding.
            actual = x.float() + delta.bfloat16().float()
        else:
            actual = scaled
        r = residual[valid]
        record = dict(scaled_input=differences(actual[valid], x[valid]),
                      projection=differences(learned, unit),
                      projection_repeat=differences(project(gate), learned),
                      residual=differences(r + learned, r + unit),
                      increment_vs_p2=alignment(change, reference))
        if path in ("P3", "P3BF"):
            increment = fp_delta if path == "P3" else bf_delta
            record["branch_vs_fp32_p2"] = alignment(increment, fp_ref)
            if path == "P3BF":
                record["branch_vs_p3"] = alignment(increment, fp_delta)
        out[path] = record
    return out


@torch.no_grad()
def layers(net, items, device):
    totals = defaultdict(lambda: defaultdict(int))

    def residual_hook(module, args):
        nonlocal residual
        residual = args[0]

    def input_hook(module, args):
        nonlocal index
        step, offset = divmod(index, len(LAYERS))
        layer = LAYERS[offset]
        require(module is net.base.model.layers[layer].self_attn.o_proj and step < K,
                "Unexpected loop traversal")
        result = layer_stats(args[0], residual, module, net._active_gate, valid)
        for path, metrics in result.items():
            for metric, values in metrics.items():
                acc = totals[step, layer, path, metric]
                for key, value in values.items():
                    acc[key] += value
        index += 1

    with ExitStack() as hooks, model.autocast_ctx(device):
        for layer in net._middle_layers():
            hooks.callback(layer.register_forward_pre_hook(residual_hook).remove)
            hooks.callback(layer.self_attn.o_proj.register_forward_pre_hook(input_hook, prepend=True).remove)
        for tokens, ends, _ in items:
            index, residual = 0, None
            valid = torch.arange(tokens.shape[1], device=device)[None] <= ends[:, None]
            net(tokens, ends, K)
            require(index == K * len(LAYERS), "Missing layer observations")

    records = {}
    for (step, layer, path, metric), stats in totals.items():
        row = records.setdefault((step, layer), dict(round=step, layer=layer, paths={}))
        row["paths"].setdefault(path, {})[metric] = summarize({k: float(v) for k, v in stats.items()})
    return list(records.values())


def compare(z, base, gold):
    require(z.shape == base.shape and np.isfinite(z).all() and np.isfinite(base).all(), "Nonfinite or malformed scores")
    if gold is not None:
        return intervene.compare(z, base, gold)
    return dict(changed=int((z.argmax(1) != base.argmax(1)).sum()),
                max_abs_logit_change=float(np.abs(z - base).max()))


@torch.no_grad()
def timed(net, batches, device, variant):
    items, labels, _ = batches
    net.intervention = variant
    z = torch.full((len(labels), 4), torch.nan, device=device)
    with model.autocast_ctx(device):
        net(*items[0][:2], K)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for tokens, ends, ix in items:
            z[ix] = net(tokens, ends, K).float()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    return z.cpu().numpy(), dict(seconds=seconds, ms_per_sample=1000 * seconds / len(z),
                                 peak_gib=torch.cuda.max_memory_allocated() / 2**30)


@torch.no_grad()
def replay(lm, arm, state, cfg, batches, device, gold, original):
    results = {}
    observations = None
    for path in model.GATE_PATHS:
        net = intervene.Probe(lm, arm, gate_path=path).to(device)
        try:
            net.load_state_dict(state, strict=True)
            require(sum(p.numel() for p in net.parameters() if p.requires_grad) == cfg["params"]
                    and train._new_param_names(net) == cfg["new_param_names"]
                    and all(net.base.model.layers[i] is lm.model.layers[i] for i in LAYERS),
                    "Checkpoint architecture mismatch")
            net.eval().requires_grad_(False)
            if path == "P0":
                gates = intervene.gate_stats(net)
                if original is None:
                    observations = layers(net, batches[0], device)
            times = {}
            learned, times["learned"] = timed(net, batches, device, "original")
            if path == "P0" and original is not None:
                require(np.array_equal(learned, original), "P0 deviates from archived dev K3")
            repeat, times["repeat"] = timed(net, batches, device, "original")
            one, times["one"] = timed(net, batches, device, "gate_one")
            reverse, times["reverse"] = timed(net, batches, device, "gate_reverse")
            if path == "P0":
                require(np.array_equal(learned, one) and np.array_equal(learned, reverse),
                        "Legacy P0 gate intervention changed logits")
                base_one, base_learned = one, learned
            metrics = dict(learned_vs_one=compare(learned, one, gold),
                           repeat_vs_learned=compare(repeat, learned, gold),
                           reverse_vs_learned=compare(reverse, learned, gold),
                           one_vs_p0=compare(one, base_one, gold),
                           learned_vs_p0=compare(learned, base_learned, gold))
            results[path] = dict(metrics, timing=times)
            print(path, metrics["learned_vs_one"], times["learned"], flush=True)
        finally:
            net.remove_gate_hooks()
    return dict(gates_by_zero_based_layer=gates, layers=observations, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="gateprobe01")
    p.add_argument("--arm", choices=("E6", "E7"), required=True)
    p.add_argument("--split", choices=("train", "dev"), required=True)
    args = p.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_id) and args.run_id != SOURCE,
            "Expected a new run ID")
    folder = train.run_dir(SOURCE, args.arm, SEED)
    output = train.run_dir(args.run_id, args.arm, SEED) / f"{args.split}.json"
    require(output.resolve() == output and not os.path.lexists(output), f"Unsafe output: {output}")
    require(getattr(intervene.gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py")
    torch.set_num_threads(3)
    device = model.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg, rows, gold, original, hashes = get_inputs(folder, args.arm, args.split)
    code = {Path(m.__file__).name: train.sha256_file(Path(m.__file__))
            for m in (model, train, intervene)}
    code[Path(__file__).name] = train.sha256_file(Path(__file__))
    diff = subprocess.check_output(["git", "-C", str(train.ROOT), "diff", "HEAD", "--", "QwenLogic"])
    tok, lm = model.load_tokenizer_and_model(train.MODEL_DIR, device)
    batches = model.make_batches(rows, tok, device)
    require(np.array_equal(batches[1].cpu().numpy(), gold), "Batch label mismatch")
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    result = replay(lm, args.arm, state, cfg, batches, device, gold if args.split == "dev" else None, original)
    result.update(**vars(args), source_run_id=SOURCE, seed=SEED, k=K, n=len(rows),
                  ids=[str(r["example_id"]) for r in rows], sha256=hashes, source_sha256=code,
                  git_diff_sha256=hashlib.sha256(diff).hexdigest(),
                  environment=train.env_info(device, train.MODEL_DIR),
                  precision=dict(autocast="bfloat16", gate="float32", tf32=torch.backends.cuda.matmul.allow_tf32),
                  p0_exact_dev_replay=True if original is not None else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    intervene.publish(output, result)
    print(output, flush=True)


if __name__ == "__main__":
    main()
