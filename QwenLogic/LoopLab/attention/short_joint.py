"""T1C/D joint K1/K3 training using the S4J/A objectives on a four-layer early window."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys

if __name__ == "__main__" and "--deterministic" in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import transfer_train as transfer
from attention.transfer_train import dt, require, save_json
import gpu_policy

OBJECTIVES = {"T1C": "S4J", "T1D": "S4A"}
WINDOW = dict(start=6, end=9, width=4, method="euler")
ARMS = {name: dict(transfer.ARMS[obj], budgets=[1, 2, 3], window=WINDOW) for name, obj in OBJECTIVES.items()}


class ShortJoint(dt.Decision):
    def __init__(self, lm, arm):
        super().__init__(lm, "E0")
        # transfer.update reads the S4 objective and token budget from net.arm.
        self.arm, self.spec = OBJECTIVES[arm], ARMS[arm]

    def prefix(self, x):
        core = self.base.model
        h = core.embed_tokens(x)
        pos = torch.arange(x.shape[1], device=x.device)[None]
        pe = core.rotary_emb(h, position_ids=pos)
        return self.segment(h, 0, WINDOW["start"], pe, pos), pe, pos

    def loop_step(self, h, pe, pos, ends, step, total, damp=True):
        require(total in self.spec["budgets"] and 0 <= step < total and damp, "Invalid T1 budget")
        q = self.segment(h, WINDOW["start"], WINDOW["end"]+1, pe, pos)
        return q if total == 1 else torch.lerp(h.float(), q.float(), 1./total).to(q.dtype)

    def decode(self, h, ends, pe, pos):
        h = self.segment(h, WINDOW["end"]+1, 28, pe, pos)
        h = self.base.model.norm(h[torch.arange(len(h), device=h.device), ends])
        with torch.autocast(device_type=h.device.type, enabled=False):
            return h.float() @ self.base.lm_head.weight[32:36].float().T


def configuration(args, net, info, nt):
    alias = argparse.Namespace(**vars(args))
    alias.arm = net.arm
    cfg = transfer.configuration(alias, net, info, nt)
    cfg["arm"] = args.arm
    return cfg


def train(net, ds, valid, cfg, out):
    # The shared runner logs a ten-layer cost estimate. Recompute actual cost from
    # the same shuffled batches, including the truncated smoke schedule.
    print("S4 runner logs 76-layer estimates. T1 actual counts follow and are stored in train.json.", flush=True)
    meta = transfer.run_epochs(net, ds, valid, cfg, out)
    rng = random.Random(cfg["seed"])
    depth = sum(28 + (k-1)*WINDOW["width"] for k in cfg["joint_budgets"])
    for row in meta["history"]:
        order = list(range(len(ds[0])))
        rng.shuffle(order)
        if cfg["smoke"]:
            order = order[:2]
        tokens = sum(ds[0][i][0].numel() for i in order)
        require(row["layer_tokens"] == tokens*76, "S4 batch schedule or cost convention changed")
        row["layer_tokens"] = tokens*depth
        print("T1 actual epoch", row["epoch"], "layer_tokens", row["layer_tokens"], flush=True)
    meta["layer_tokens"] = sum(row["layer_tokens"] for row in meta["history"])
    return meta


def verify_single(net, valid, k1, meta):
    single = dt.Decision(net.base, "B0")
    other = dt.predict(single, valid, 1)[0].cpu()
    require(torch.equal(other, k1), "Reloaded K1 differs from native single pass")
    meta.update(exact_k1=True, k1_max_abs_diff=0.)


def run(args):
    require(args.deterministic and 0 <= args.seed < 2**32 and 0 < args.micro_scale <= 1,
            "Expected deterministic training, valid seed and micro-scale")
    require(args.run_id not in ("reference", "decision01", "transfer01"), "New run ID required")
    out = dt.tr.run_dir(args.run_id, args.arm, args.seed)
    require(out.resolve() == out, "Symlinked output")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = dt.select_device(args.cpu)
    if not args.cpu:
        require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected a single CUDA GPU")
        gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        require(args.micro_scale <= (0.25 if gib < 20 else 0.5 if gib < 26 else 1.),
                "Reduce --micro-scale for all matched arms")
    if not args.eval:
        out.mkdir(parents=True, exist_ok=False)
    info = transfer.provenance(device, ARMS[args.arm])
    path = Path(__file__).resolve()
    info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = dt.tr.sha256_file(path)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    rows, dev, _ = dt.tr.load_chinese_splits()
    dt.check_dev(dev)
    valid = dt.make_batches(dev, tok, device)
    net = ShortJoint(lm, args.arm).to(device)
    if args.eval:
        cfg = json.loads((out/"config.json").read_text(encoding="utf8"))
        expected = configuration(args, net, info, cfg["data"]["train_tokens"])
        require(cfg["arm_spec"] == net.spec and cfg["hyperparameters"] == expected["hyperparameters"],
                "T1 training protocol mismatch")
        meta = dt.evaluate(args, out, info, net, dev, valid)
        with np.load(out/"dev.npz", allow_pickle=False) as data:
            verify_single(net, valid, torch.from_numpy(data["logits"][:, 0]), meta)
        meta.update(train_sha256=dt.tr.sha256_file(out/"train.json"), dev_sha256=dt.tr.sha256_file(out/"dev.npz"))
        save_json(out/"eval_dev.json", meta)
        return meta
    dataset = dt.make_batches(rows, tok, device)
    require(len(dataset[0])*transfer.HYPER["epochs"] == dt.EXPECTED_UPDATES, "Expected original training schedule")
    cfg = configuration(args, net, info, dataset[2])
    save_json(out/"config.json", cfg)
    meta = train(net, dataset, valid, cfg, out)
    if args.smoke:
        ks = cfg["budgets"]
        before = [dt.predict(net, valid, k)[0].cpu() for k in ks]
        del net, lm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _, fresh = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
        loaded = dt.reload_model(ShortJoint(fresh, args.arm).to(device), out/"best.pt")
        for k, z in zip(ks, before, strict=True):
            require(torch.equal(z, dt.predict(loaded, valid, k)[0].cpu()), "Reload logits changed")
        verify_single(loaded, valid, before[0], meta)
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
