"""Replay dev K=3 and probe one learned mechanism at a time (plan §4.3).

From LoopLab: ../../.venv/bin/python ../RecurStudy/run_on_card.py 2 \
    attention/intervene.py --run-id pilot01 --arm E7 --seed 42
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attention_eval
import attention_model as model
import attention_report as report
import attention_train as train
import corpus
import gpu_policy

K = 3
LAYERS = range(*model.LOOP_LAYERS)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


class Probe(model.AttentionDamped):
    """Only remap the learned signals. The inherited loop owns the true round and mask."""
    intervention = "original"

    def condition(self, step, total):
        if self.intervention == "condition_reverse":
            step = total - 1 - step
        value = super().condition(step, total)
        return torch.zeros_like(value) if self.intervention == "condition_zero" else value

    def gate_for(self, step, offset):
        if self.intervention == "gate_mean":
            # Average the three learned coefficients, not logits or the unused K4 row.
            learned = super().gate_for
            return torch.stack([learned(t, offset) for t in range(K)]).mean(0)
        if self.intervention == "gate_reverse":
            step = K - 1 - step
        gate = super().gate_for(step, offset)
        return torch.ones_like(gate) if self.intervention == "gate_one" else gate

    def _scale_o_proj_input(self, module, args):
        if self._active_gate is not None:
            require(args[0].dtype == torch.bfloat16 and self._active_gate.dtype == torch.float32,
                    "Unexpected o_proj input or gate precision")
        return super()._scale_o_proj_input(module, args)

    def variants(self):
        yield "original"
        yield "repeat"
        if self.use_condition:
            yield "condition_zero"
            yield "condition_reverse"
        if self.use_gate:
            yield "gate_one"
            yield "gate_reverse"
            yield "gate_mean"


def distribution(values):
    x = values.detach().float().cpu().numpy().astype(np.float64)
    require(np.isfinite(x).all(), "Nonfinite gate")
    return dict(n=x.size, non_one=int((x != 1).sum()), non_one_fraction=float((x != 1).mean()),
                min=float(x.min()), max=float(x.max()), mean=float(x.mean()), std=float(x.std()),
                values_by_round_head=x.tolist())


@torch.no_grad()
def gate_stats(net):
    if not net.use_gate:
        return None
    require(net.intervention == "original", "Collect only unmodified gates")
    result = {}
    for offset, layer in enumerate(LAYERS):
        gates = torch.stack([net.gate_for(step, offset) for step in range(K)])
        cast = "bf16" if net.gate_path == "P0" else "hypothetical_bf16"
        result[str(layer)] = {"fp32": distribution(gates), cast: distribution(gates.bfloat16())}
    return result


def inputs(folder, arm, seed, run_id):
    def read(name, **expected):
        obj = json.loads((folder / name).read_text("utf8"))
        for field, value in dict(expected, arm=arm, seed=seed, run_id=run_id).items():
            require(obj.get(field) == value, f"{name}: mismatch in {field}")
        return obj

    budgets = model.arm_budgets(arm)
    spec = model.ARM_SPECS[arm]
    cfg = read("config.json", smoke=False, budgets=budgets, selection_budget=K, arm_spec=spec,
               mode=spec["mode"], use_gate=spec["gate"], use_condition=spec["condition"], single=False)
    path = attention_eval._evaluation_path(cfg, folder)
    params = dict(params=cfg["params"], new_params=cfg["new_params"])
    meta = read("train.json", smoke=False, updates=801, selection_k=K, device="cuda", **params)
    delta = meta["new_param_delta"]
    require(delta and set(delta) == set(cfg["new_param_names"]) and all(v > 0 for v in delta.values()),
            "Unfinished training")
    expected = report.index_rows("dev")
    require(len(expected) == 1562, "Unexpected dev size")
    hashes = {name: train.sha256_file(folder / name) for name in
              ("config.json", "train.json", "best.pt", "eval_dev.json", "dev.npz")}
    hashes["eval_index.csv"] = train.sha256_file(report.INDEX)
    evaluation = read("eval_dev.json", split="dev", n=len(expected), budgets=budgets, device="cuda",
         checkpoint_sha256=hashes["best.pt"], eval_index_sha256=hashes["eval_index.csv"],
         validation=dict(ids_match=True, gold_match=True, budget_order=budgets, finite=True), **params)
    for item in (meta, evaluation):
        require(item.get("gate_path", "P0") == path, "Gate path mismatch")
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        z, gold = data["logits"], data["gold"]
        report.validate_score_arrays(data["ids"], gold, z, expected, budgets, arm=arm)
        require(z.dtype == np.float32 and gold.shape == (len(expected),), "Unexpected score format")

    manifest = cfg["data"]["manifest"]
    require(manifest["eval_index_sha256"] == hashes["eval_index.csv"], "Training index mismatch")
    hashes["dev_zh.txt"] = train.sha256_file(train.DATA_DIR / "dev_zh.txt")
    dev = next(f for f in manifest["files"] if f["file"] == "dev_zh.txt")
    require(dev["ok"] and hashes["dev_zh.txt"] == dev["actual_sha256"] == dev["expected_sha256"],
            "Dev data checksum mismatch")
    ids = [r["example_id"] for r in expected]
    keep = set(ids)
    rows = [r for r in corpus.raw("dev") if str(r["example_id"]) in keep]
    require([str(r["example_id"]) for r in rows] == ids and
            [r["answer"] for r in rows] == gold.tolist(), "Dev rows disagree with index")

    models = train.model_hashes(train.MODEL_DIR)
    if "gate_path" in cfg:
        require(evaluation["config_sha256"] == hashes["config.json"], "Evaluation config changed")
        for key in ("precision", "source_sha256", "model_sha256"):
            require(cfg[key] == evaluation[key], f"Evaluation mismatch: {key}")
        require(cfg["model_sha256"] == models, "Training model hash mismatch")
        require(cfg["source_sha256"] == train.source_hashes(), "Training source hash mismatch")
        require(cfg["precision"]["gate_path"] == path, "Training precision mismatch")
    hashes.update({"model/" + name: digest for name, digest in models.items()})
    return cfg, rows, gold, z[:, budgets.index(K)], hashes


def compare(z, original, gold):
    require(z.shape == original.shape and np.isfinite(z).all(), "Invalid intervention logits")
    metrics = report.metrics_for_logits(z, gold)
    hits, pred = metrics.pop("hits"), metrics.pop("pred")
    base = original.argmax(axis=1)
    right = base == gold
    return dict(metrics, fixed=int((hits & ~right).sum()), spoiled=int((~hits & right).sum()),
                changed=int((pred != base).sum()), changed_pct=float((pred != base).mean() * 100),
                max_abs_logit_change=float(np.abs(z - original).max()))


@torch.no_grad()
def replay(net, batches, device, gold, original):
    items, y, _ = batches
    require(np.array_equal(y.cpu().numpy(), gold), "Batch labels disagree with dev")
    results = {}
    for variant in net.variants():
        net.intervention = "original" if variant == "repeat" else variant
        logits = torch.full((len(y), 4), float("nan"), device=device, dtype=torch.float32)
        with model.autocast_ctx(device):
            for x, ends, ix in items:
                logits[ix] = net(x, ends, K).float()
        z = logits.cpu().numpy()
        metrics = compare(z, original, gold)
        print(variant, metrics, flush=True)
        if variant == "original":
            require(np.array_equal(z, original), "Original K=3 logits differ from dev.npz")
        results[variant] = metrics
    return results


def publish(path, result):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as tmp:
        try:
            json.dump(result, tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.flush()
            os.link(tmp.name, path)  # Atomic and fails if the destination already exists.
        finally:
            os.unlink(tmp.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arm", choices=("E4", "E5", "E6", "E7"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_id) or args.seed < 0:
        parser.error("Invalid run ID or seed")
    if not getattr(gpu_policy.select, "active", False):
        parser.error("Use RecurStudy/run_on_card.py with a physical GPU index")
    folder = train.run_dir(**vars(args))
    output = folder / "interventions.json"
    require(not os.path.lexists(output), f"Refusing to overwrite {output}")
    torch.set_num_threads(3)
    device = model.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA device")
    cfg, rows, gold, original, hashes = inputs(folder, **vars(args))
    tok, lm = model.load_tokenizer_and_model(train.MODEL_DIR, device)
    path = cfg.get("gate_path", "P0")
    precision = train.precision_info(device, path)
    if "gate_path" in cfg:
        require(cfg["precision"] == precision, "Current precision differs from training")
    net = Probe(lm, args.arm, gate_path=path).to(device)
    try:
        state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        del state
        require(sum(p.numel() for p in net.parameters() if p.requires_grad) == cfg["params"]
                and train._new_param_names(net) == cfg["new_param_names"]
                and all(net.base.model.layers[i] is lm.model.layers[i] for i in LAYERS),
                "Checkpoint architecture mismatch")
        net.eval().requires_grad_(False)
        gates = gate_stats(net)
        results = replay(net, model.make_batches(rows, tok, device), device, gold, original)
        publish(output, dict(**vars(args), split="dev", k=K, n=len(rows), sha256=hashes,
                             gate_path=path, precision=precision,
                             repeat_max_abs_logit_error=results["repeat"]["max_abs_logit_change"],
                             environment=train.env_info(device, train.MODEL_DIR),
                             gates_by_zero_based_layer=gates, results=results))
        print(output, flush=True)
    finally:
        net.remove_gate_hooks()


if __name__ == "__main__":
    main()
