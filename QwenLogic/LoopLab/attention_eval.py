"""注意力实验评测入口：严格加载配置与权重，按划分独立写入分数（默认只评 dev）。

输出到 仓库根目录/.local/attention/<run_id>/<arm>/s<seed>/：
  <split>.npz  含 ids[N]、gold[N]、logits[N,D,4]（预算顺序见 config.json / eval_<split>.json）
  eval_<split>.json  含每预算独立前向的延迟、峰值显存与校验信息
"""
from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch

from attention_model import (
    ALL_ARMS,
    ARM_SPECS,
    AttentionDamped,
    arm_budgets,
    autocast_ctx,
    load_tokenizer_and_model,
    make_batches,
    select_device,
)
from attention_report import ARM_BUDGETS, index_rows, validate_score_arrays
from attention_train import (
    MODEL_DIR,
    env_info,
    load_chinese_splits,
    provenance,
    validate_gate_path,
    run_dir,
    save_json,
    sha256_file,
)

SPLITS = ("dev", "test")


def _check_provenance(config, current):
    for key in ("precision", "source_sha256", "model_sha256"):
        if config.get(key) != current[key]:
            raise ValueError(f"评测与训练不匹配: {key}")
    if config["data"]["manifest"] != current["data_manifest"]:
        raise ValueError("评测题库或索引与训练不一致")
    saved, env = config["environment"], current["environment"]
    for key in ("device", "python", "torch", "transformers", "numpy", "torch_cuda", "torch_hip"):
        if key not in saved or saved[key] != env[key]:
            raise ValueError(f"评测环境与训练不匹配: {key}")
    # 同型号 GPU 可更换卡号，单独评测统一使用指定的计时卡。
    if saved.get("gpu", {}).get("name") != env.get("gpu", {}).get("name"):
        raise ValueError("评测和训练 GPU 型号不一致")


def _evaluation_path(config, outdir):
    if config.get("short") or config.get("smoke"):
        raise ValueError("短跑和冒烟检查点不得用于正式评测")
    gate_path = config.get("gate_path", "P0")
    validate_gate_path(config["arm"], gate_path)
    if "gate_path" not in config:
        if any(k in config for k in ("precision", "source_sha256", "model_sha256", "short")):
            raise ValueError("精度实验配置缺少 gate_path")
        return "P0"  # 兼容旧检查点
    meta = json.loads((outdir / "train.json").read_text(encoding="utf8"))
    if (meta.get("short") is not False or meta.get("smoke") is not False or
            any(meta.get(k) != config[k] for k in ("run_id", "arm", "seed", "gate_path"))):
        raise ValueError("训练元数据与配置不一致")
    for name, key in (("config.json", "config_sha256"), ("best.pt", "checkpoint_sha256")):
        if meta.get(key) != sha256_file(outdir / name):
            raise ValueError(f"训练未完成或文件已变化: {name}")
    return gate_path


def evaluate(arm: str, seed: int, run_id: str, split: str = "dev",
             cpu: bool = False, threads: int = 3, model_dir: Path = MODEL_DIR) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"未知实验路线: {arm}")
    if split not in SPLITS:
        raise ValueError(f"不支持的划分: {split}（仅 dev/test）")
    outdir = run_dir(run_id, arm, seed)
    cfg_path = outdir / "config.json"
    ckpt_path = outdir / "best.pt"
    if not cfg_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"缺少训练产物: {outdir}")

    config = json.loads(cfg_path.read_text(encoding="utf8"))
    if config.get("arm") != arm or int(config.get("seed", -1)) != seed or config.get("run_id") != run_id:
        raise ValueError(f"配置与命令行参数不一致: {config.get('run_id')}/{config.get('arm')}/s{config.get('seed')}")
    gate_path = _evaluation_path(config, outdir)
    budgets = list(config["budgets"])
    if budgets != ARM_BUDGETS[arm] or budgets != arm_budgets(arm):
        raise ValueError(f"预算顺序配置异常: {budgets}")

    torch.set_num_threads(threads)
    device = select_device(cpu)
    if "gate_path" in config:
        current = provenance(device, model_dir, gate_path)
        _check_provenance(config, current)
    tok, lm = load_tokenizer_and_model(Path(model_dir), device)
    net = AttentionDamped(lm, arm, gate_path=gate_path).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_keys = set(net.state_dict().keys())
    state_keys = set(state.keys())
    if state_keys != model_keys:
        raise ValueError(
            f"state_dict 键不匹配: 缺少 {sorted(model_keys - state_keys)[:5]}，"
            f"多余 {sorted(state_keys - model_keys)[:5]}"
        )
    net.load_state_dict(state, strict=True)
    del state
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if trainable != int(config["params"]):
        raise ValueError(f"可训练参数数量与配置不一致: {trainable} != {config['params']}")
    # 共享层身份与新增参数键核对
    for i in range(9, 19):
        if id(net.base.model.layers[i]) != id(lm.model.layers[i]):
            raise AssertionError("循环层未保持共享对象身份")
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    train, dev, test = load_chinese_splits()
    rows = dev if split == "dev" else test
    expected = index_rows(split)
    ids = [str(r["example_id"]) for r in rows]
    gold = [int(r["answer"]) for r in rows]
    if ids != [r["example_id"] for r in expected] or gold != [r["answer"] for r in expected]:
        raise ValueError(f"{split} 顺序或标签与 data/eval_index.csv 不一致，拒绝评测")

    items, y, _ = make_batches(rows, tok, device)
    n = len(y)
    assert n == len(expected)
    logits_per_budget = []
    latency = {}
    peak_all = 0.0
    total_seconds = 0.0
    for k in budgets:
        # 每个预算完整前向：预热一次 -> 同步 -> 独立计时整个划分
        x0, end0, _ = items[0]
        with torch.no_grad(), autocast_ctx(device):
            net(x0, end0, k)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        z = torch.empty((n, 4), device=device, dtype=torch.float32)
        with torch.no_grad(), autocast_ctx(device):
            for x, end, ix in items:
                out = net(x, end, k)
                if not torch.isfinite(out).all():
                    raise FloatingPointError(f"{arm} K={k} 出现非有限 logits")
                z[ix] = out.float()
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        latency[str(k)] = dict(
            seconds=round(seconds, 4),
            ms_per_sample=round(1000.0 * seconds / n, 4),
            peak_gib=round(peak, 3),
            batch_count=len(items),
        )
        peak_all = max(peak_all, peak)
        total_seconds += seconds
        logits_per_budget.append(z)
        print(f"{arm} s{seed} {split} K={k} sec={seconds:.2f} ms/sample={1000*seconds/n:.2f} peak={peak:.2f}",
              flush=True)
    logits = torch.stack(logits_per_budget, dim=1).cpu().numpy().astype(np.float32)  # [N, D, 4]
    ids_arr = np.array(ids)
    gold_arr = np.array(gold, dtype=np.int64)
    validate_score_arrays(ids_arr, gold_arr, logits, expected, budgets, arm=arm)

    out_npz = outdir / f"{split}.npz"
    tmp = out_npz.with_name(out_npz.name + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, ids=ids_arr, gold=gold_arr, logits=logits)
    tmp.replace(out_npz)

    meta = dict(
        run_id=run_id, arm=arm, seed=seed, split=split, n=n, budgets=budgets,
        params=int(config["params"]), new_params=int(config["new_params"]),
        gate_path=gate_path, config_sha256=sha256_file(cfg_path),
        device=str(device), latency=latency, seconds_total=round(total_seconds, 4),
        peak_gib=round(peak_all, 3),
        checkpoint_sha256=sha256_file(ckpt_path),
        eval_index_sha256=sha256_file(Path(__file__).resolve().parent / "data" / "eval_index.csv"),
        validation=dict(ids_match=True, gold_match=True, budget_order=budgets, finite=True),
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        environment=env_info(device, Path(model_dir)),
    )
    if "gate_path" in config:
        for key in ("precision", "source_sha256", "model_sha256"):
            meta[key] = current[key]
    save_json(outdir / f"eval_{split}.json", meta)
    print(f"eval DONE {arm} s{seed} {split} -> {out_npz}", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", required=True, choices=ALL_ARMS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    a = p.parse_args()
    evaluate(a.arm, a.seed, a.run_id, a.split, a.cpu, a.threads, a.model_dir)


if __name__ == "__main__":
    main()
