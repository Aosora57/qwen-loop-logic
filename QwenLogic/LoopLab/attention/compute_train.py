"""U1 controls and U3S, independent of historical runs. Use run_on_card.py 3 or 4."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import short_joint as joint
from attention.short_joint import dt, require, save_json, transfer
from attention.preservation_timing import card

BATCHES = 267
LIMIT = 2350
TOTAL = dict(U1B=1831, U1C=801, U1D=801, U1Cx=1424, U1Dx=1602, U3S=801)
BALANCED = ("U1D", "U1Dx")
POLICY = dict(U1B="fixed K1", U1C="fixed K3", U1Cx="fixed K3", U3S="independent K1,K2; mean loss",
              U1D="balanced K1,K3 pairs", U1Dx="balanced K1,K3 pairs")
ARMS = {"U1B": dict(dt.ARMS["B0"], joint_budgets=[1], window=None)}
for name in ("U1C", "U1D", "U1Cx", "U1Dx"):
    ARMS[name] = dict(joint.ARMS["T1C"], joint_budgets=[] if name in BALANCED else [3])
ARMS["U3S"] = dict(joint.ARMS["T1C"], joint_budgets=[1, 2], selection_budget=2, budgets=[1, 2])


def cuts(total):
    return [round(total*i/3) for i in (1, 2, 3)]


def schedule(arm, seed, batches, total):
    """Never reset the shuffled order or paired-budget stream at a selection boundary."""
    data_rng, k_rng = random.Random(seed), random.Random(2026+seed)
    for i in range(total):
        if i % batches == 0:
            order = list(range(batches))
            data_rng.shuffle(order)
        if arm in BALANCED:
            k = k_rng.choice((1, 3)) if i % 2 == 0 else 4-k
            ks = [k]
        else:
            ks = ARMS[arm]["joint_budgets"]
        yield order[i % batches], ks


def backbone(lm, arm):
    net = dt.Decision(lm, "B0") if arm == "U1B" else joint.ShortJoint(lm, "T1C")
    net.arm, net.spec = arm, ARMS[arm]
    return net


def configuration(args, net, info, nt):
    cfg = dt.configuration(args, net, info, nt)
    steps = TOTAL[args.arm]
    full, tail = divmod(steps, BATCHES)
    cfg["hyperparameters"].update(epochs=full+int(tail>0), full_passes=full, tail_batches=tail,
         schedule_steps=steps, selection_steps=cuts(steps), microbatch_token_budget=LIMIT,
         budget_sampling=POLICY[args.arm], budget_seed=2026+args.seed if args.arm in BALANCED else None)
    return cfg


def geometry(batch, scale):
    x, pos, ix = batch
    width = x.shape[1]
    size = max(1, int(LIMIT*scale)//width)
    lengths = (pos[:, -1]+1).cpu().tolist()
    require(len(lengths) == len(ix) and min(lengths) > 0 and max(lengths) <= width, "Bad endpoints")
    micro = []
    for i in range(0, len(ix), size):
        part = lengths[i:i+size]
        micro.append(dict(n=len(part), valid_tokens=sum(part), padded_tokens=len(part)*width))
    return dict(n=len(ix), width=width, valid_tokens=sum(lengths), padded_tokens=x.numel(),
                padding_tokens=x.numel()-sum(lengths), microbatches=micro)


def costs(shape, budgets):
    """Dense Q/K/V/O + 3 FFN projections and lower-triangular QK/AV. Exclude norms and readout."""
    depth = sum(28+4*(k-1) for k in budgets)
    padded = shape["padded_tokens"]
    projection = depth*padded*1024*(2*2048+2*1024+3*3072)
    attention = depth*shape["n"]*shape["width"]*(shape["width"]+1)*2048
    return dict(forward_examples=shape["n"]*len(budgets), forward_tokens=padded*len(budgets),
                forward_valid_tokens=shape["valid_tokens"]*len(budgets),
                layer_tokens=depth*padded, valid_layer_tokens=depth*shape["valid_tokens"],
                projection_macs=projection, attention_macs=attention, forward_flops=2*(projection+attention))


def update(net, ds, b, budgets, shape, state, scheduler):
    x, pos, ix = ds[0][b]
    params, master, opt = state
    opt.zero_grad(set_to_none=True)
    net.zero_grad(set_to_none=True)
    start = 0
    total = 0.
    for part in shape["microbatches"]:
        sel = slice(start, start+part["n"])
        start = sel.stop
        with dt.autocast_ctx(x.device):
            gold = ds[1][ix[sel]]
            losses = [transfer.loss(net(x[sel], pos[sel], k), gold) for k in budgets]
            combined = losses[0] if len(losses) == 1 else .5*(losses[0]+losses[1])
            value = combined.sum()/len(ix)
        total += float(value.detach())
        require(math.isfinite(total), "Nonfinite loss")
        value.backward()
    require(start == len(ix), "Incomplete microbatch sequence")
    with torch.no_grad():
        for p, f in zip(params, master, strict=True):
            require(p.grad is not None, "Disconnected parameter")
            f.grad = p.grad.float()
            p.grad = None
    norm = torch.nn.utils.clip_grad_norm_(master, dt.tr.HYPER["grad_clip"], error_if_nonfinite=True)
    opt.step()
    scheduler.step()
    dt.tr._copy_master_weights(net, params, master)
    opt.zero_grad(set_to_none=True)
    return total, float(norm)


def totals(steps):
    keys = ("n", "valid_tokens", "padded_tokens", "padding_tokens", "forward_examples", "forward_tokens",
            "forward_valid_tokens", "layer_tokens", "valid_layer_tokens", "projection_macs",
            "attention_macs", "forward_flops")
    sums = {k: sum(s[k] for s in steps) for k in keys}
    hist = [0]*5
    for item in steps:
        for k in item["budgets"]:
            hist[k] += 1
    return dict(**sums, budget_hist=hist, microbatch_count=sum(len(s["microbatches"]) for s in steps),
                loss=sum(s["loss"]*s["n"] for s in steps)/sums["n"],
                grad_mean=sum(s["grad_norm"] for s in steps)/len(steps), grad_max=max(s["grad_norm"] for s in steps))


def train(net, ds, valid, cfg, out):
    bs, y, nt = ds
    hp, smoke = cfg["hyperparameters"], cfg["smoke"]
    scheduled = hp["schedule_steps"]
    stop = 2 if smoke else scheduled
    endpoints = [stop] if smoke else hp["selection_steps"]
    shapes = [geometry(batch, hp["micro_scale"]) for batch in bs]
    state = dt.training_state(net, y.device)
    scheduler = dt.tr._scheduler(state[-1], scheduled)
    steps, history, candidate_logits = [], [], []
    chosen, best = None, (-1, -math.inf)
    select = cfg["selection_budget"]
    run = schedule(cfg["arm"], cfg["seed"], len(bs), stop)
    offset = 0
    for stage, endpoint in enumerate(endpoints, 1):
        net.train()
        dt.sync(y.device, reset=True)
        start = time.perf_counter()
        for step in range(offset+1, endpoint+1):
            b, ks = next(run)
            shape = shapes[b]
            lr = state[-1].param_groups[0]["lr"]
            value, norm = update(net, ds, b, ks, shape, state, scheduler)
            item = dict(step=step, data_pass=(step-1)//len(bs)+1, batch=b, budgets=ks, lr=lr,
                        loss=value, grad_norm=norm, **shape, **costs(shape, ks))
            steps.append(item)
            if step in (1, 2, 10, endpoint) or step % 80 == 0:
                print(cfg["arm"], step, "K", ks, "loss", value, "grad", norm, "lr", lr, flush=True)
        dt.sync(y.device)
        row = dict(epoch=stage, start_step=offset+1, end_step=endpoint, seconds=round(time.perf_counter()-start, 4),
                   peak=dt.peak(y.device), **totals(steps[offset:endpoint]))
        if smoke:
            dt.tr.save_state(net, out/"best.pt")
        else:
            z = dt.predict(net, valid, select)[0]
            candidate_logits.append(z.cpu().numpy())
            dev = dt.score(z, valid[1])
            rank = dev["correct"], -dev["nll"]
            row.update(dev=dev, selected=rank > best)
            if rank > best:
                best, chosen = rank, stage
                dt.tr.save_state(net, out/"best.pt")
        history.append(row)
        offset = endpoint
        print("stage", row, flush=True)
    require(len(steps) == stop and scheduler.last_epoch == stop, "Incomplete schedule")
    meta = {k: cfg[k] for k in ("run_id", "arm", "seed", "smoke", "short", "gate_path", "params",
                                  "new_params", "base_params", "head", "deterministic")}
    meta.update(updates=stop, train_tokens=nt, selection_k=select, chosen=chosen, history=history,
                chosen_step=endpoints[chosen-1] if chosen else None, steps=steps, micro_scale=hp["micro_scale"],
                total_seconds=round(sum(r["seconds"] for r in history), 4), peak_gib=max(r["peak"] for r in history),
                device=str(y.device), new_param_grads={}, new_param_delta={}, **totals(steps))
    if not smoke:
        rows = dt.index_rows("dev")
        ids = np.array([r["example_id"] for r in rows])
        gold = valid[1].cpu().numpy()
        logits = np.stack(candidate_logits, axis=1)
        require(logits.shape == (len(rows), 3, 4) and np.isfinite(logits).all()
                and np.array_equal(gold, [r["answer"] for r in rows]), "Candidate scores")
        with (out/"candidates.npz").open("xb") as fp:
            np.savez_compressed(fp, ids=ids, gold=gold, logits=logits, steps=endpoints, budget=select)
        meta.update(candidates_sha256=dt.tr.sha256_file(out/"candidates.npz"))
    return meta


def evaluate(args, out, info, net, dev, valid):
    cfg, t = [json.loads((out/name).read_text("utf8")) for name in ("config.json", "train.json")]
    hp = configuration(args, net, info, cfg["data"]["train_tokens"])["hyperparameters"]
    require(not cfg["smoke"] and cfg["arm_spec"] == net.spec and cfg["hyperparameters"] == hp
            and t["updates"] == hp["schedule_steps"] and t["selection_k"] == net.spec["selection_budget"]
            and t["chosen"] in (1,2,3) and t["chosen_step"] == hp["selection_steps"][t["chosen"]-1],
            "Compute schedule mismatch or smoke run")
    require(dt.tr.sha256_file(out/"candidates.npz") == t["candidates_sha256"], "Candidate digest mismatch")
    meta = dt.evaluate(args, out, info, net, dev, valid)
    with np.load(out/"dev.npz", allow_pickle=False) as data, np.load(out/"candidates.npz", allow_pickle=False) as c:
        joint.verify_single(net, valid, torch.from_numpy(data["logits"][:, 0]), meta)
        j = net.spec["budgets"].index(t["selection_k"])
        require(np.array_equal(data["ids"], c["ids"]) and np.array_equal(data["gold"], c["gold"])
                and np.array_equal(c["steps"], hp["selection_steps"]) and int(c["budget"]) == t["selection_k"]
                and np.array_equal(data["logits"][:, j], c["logits"][:, t["chosen"]-1]), "Selected replay mismatch")
    meta.update(train_sha256=dt.tr.sha256_file(out/"train.json"), dev_sha256=dt.tr.sha256_file(out/"dev.npz"),
                candidates_sha256=t["candidates_sha256"], exact_selected=True)
    save_json(out/"eval_dev.json", meta)
    return meta


def run(args):
    require(args.deterministic and 0 <= args.seed < 2**32 and 0 < args.micro_scale <= 1, "Invalid run parameters")
    out = dt.tr.run_dir(args.run_id, args.arm, args.seed)
    require(out.resolve() == out and args.run_id != "reference", "Expected a safe run ID")
    gpu = None if args.cpu else card()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(args.cpu)
    if not args.cpu:
        require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA GPU")
        gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        require(args.micro_scale <= (.25 if gib < 20 else .5 if gib < 26 else 1.), "Incompatible micro-scale")
    if not args.eval:
        out.mkdir(parents=True, exist_ok=False)
    info = transfer.provenance(device, ARMS[args.arm])
    for file in ("short_joint.py", "preservation_timing.py", "compute_train.py"):
        path = HERE/file
        info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = dt.tr.sha256_file(path)
    info["environment"]["physical_card"] = gpu
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    train_rows, dev, _ = dt.tr.load_chinese_splits()
    dt.check_dev(dev)
    valid = dt.make_batches(dev, tok, device)
    net = backbone(lm, args.arm).to(device)
    if args.eval:
        return evaluate(args, out, info, net, dev, valid)
    dataset = dt.make_batches(train_rows, tok, device)
    require(len(dataset[0]) == BATCHES, "Expected original batch count")
    if not args.cpu:
        c = lm.config
        require((c.hidden_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.intermediate_size)
                == (1024,128,16,8,3072), "Unexpected FLOP dimensions")
        require(dataset[2] == 2492412 and sum(x.numel() for x, _, _ in dataset[0]) == 2499425, "Training tokens")
    cfg = configuration(args, net, info, dataset[2])
    save_json(out/"config.json", cfg)
    meta = train(net, dataset, valid, cfg, out)
    if args.smoke:
        ks = cfg["budgets"]
        before = [dt.predict(net, valid, k)[0].cpu() for k in ks]
        del net, lm
        gc.collect()
        _, fresh = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
        loaded = dt.reload_model(backbone(fresh, args.arm).to(device), out/"best.pt")
        for k, z in zip(ks, before, strict=True):
            require(torch.equal(z, dt.predict(loaded, valid, k)[0].cpu()), "Reload logits changed")
        joint.verify_single(loaded, valid, before[0], meta)
        meta.update(eval_budgets=ks, reload_max_diff=0., state_dict_keys_match=True)
    meta.update(checkpoint_sha256=dt.tr.sha256_file(out/"best.pt"), config_sha256=dt.tr.sha256_file(out/"config.json"))
    save_json(out/"train.json", meta)
    print("done", args.arm, meta["updates"], "chosen step", meta["chosen_step"], flush=True)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro-scale", type=float, default=1.)
    p.add_argument("--deterministic", action="store_true", required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--eval", action="store_true")
    args = p.parse_args()
    args.cpu = False
    run(args)
