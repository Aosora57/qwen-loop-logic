"""注意力实验统一训练入口：preflight、冒烟测试、32 步短跑与正式训练（B0/E0–E7）。

输出目录统一为 仓库根目录/.local/attention/<run_id>/<arm>/s<seed>/，
不写入历史 runs/、summary.json、predictions.csv。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

from attention_model import (  # noqa: E402  (依赖 common 中的路径初始化)
    ALL_ARMS,
    ARM_SPECS,
    AttentionDamped,
    GATE_PATHS,
    LOOP_LAYERS,
    arm_budgets,
    autocast_ctx,
    expected_new_params,
    load_tokenizer_and_model,
    make_batches,
    predict_budgets,
    reference_bidirectional_logits,
    select_device,
)
from common import loss, save, score  # noqa: E402

ATT_DIR = ROOT / ".local" / "attention"
MODEL_DIR = HERE.parent / "model"
DATA_DIR = HERE.parent / "data"
EVAL_INDEX = HERE / "data" / "eval_index.csv"
REFERENCE_DIR = ATT_DIR / "reference"

EXPECTED_SPLIT_SIZES = (12126, 1562, 1594)

HYPER = dict(epochs=3, lr=1e-5, weight_decay=0.02, warmup_frac=0.06,
             grad_clip=1.0, optimizer="AdamW", schedule="cosine", dtype="bfloat16",
             loss="CE+0.5*Brier")
MICRO_TOKEN_BUDGET = [0, 7600, 5400, 4200, 3500]  # 按训练预算 K 取微批 token 上限（沿用 inner.py）


# ---------------------------------------------------------------------- 基础工具
def _validate_run_id(run_id: str) -> str:
    if run_id in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError(f"run_id 只能包含字母、数字、点、下划线和连字符: {run_id!r}")
    return run_id


def run_dir(run_id: str, arm: str, seed: int) -> Path:
    return ATT_DIR / _validate_run_id(run_id) / arm / f"s{seed}"


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(path)


def save_state(net: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    info = dict(sha=None, dirty=None, branch=None)
    try:
        info["sha"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
        ).strip()
        info["dirty"] = bool(status)
    except Exception:
        pass
    return info


def env_info(device: torch.device | None = None, model_dir: Path | None = None) -> dict:
    import transformers

    info = dict(
        platform=platform.platform(),
        python=sys.version.split()[0],
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
        cuda_available=bool(torch.cuda.is_available()),
        torch_cuda=torch.version.cuda,
        torch_hip=getattr(torch.version, "hip", None),
        git=git_info(),
        command=" ".join(sys.argv),
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    if model_dir is not None:
        try:
            rel = Path(model_dir).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            rel = "external_model"
        info["model_dir"] = rel
    if device is not None:
        info["device"] = str(device)
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            info["gpu"] = dict(
                name=props.name,
                count=int(torch.cuda.device_count()),
                total_memory_gib=round(props.total_memory / 2**30, 2),
            )
            info["visible_devices_env"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return info


def validate_gate_path(arm, gate_path):
    if gate_path not in GATE_PATHS or (arm == "B0" and gate_path != "P0"):
        raise ValueError(f"无效门控路径: {arm}/{gate_path}")


def source_hashes():
    # 仅核对影响模型、训练与输入的代码。报告、诊断及文档可独立更新。
    files = ("attention_train.py", "attention_model.py", "attention_masks.py",
             "common.py", "inner.py", "../RecurStudy/core.py", "../extract.py", "../corpus.py")
    return {str((HERE / name).resolve().relative_to(ROOT)): sha256_file(HERE / name)
            for name in files}


def model_hashes(model_dir):
    files = json.loads((HERE.parent / "repo.json").read_text(encoding="utf8"))["Data"]["Files"]
    hashes = {}
    for rec in files:
        path = Path(model_dir) / rec["Path"]
        digest = sha256_file(path)
        if digest != rec["Sha256"] or path.stat().st_size != rec["Size"]:
            raise ValueError(f"基座模型文件校验失败: {path}")
        hashes[rec["Path"]] = digest
    if "model.safetensors" not in hashes:
        raise ValueError("基座模型清单缺少权重")
    return hashes


def precision_info(device, gate_path):
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前设备不支持 BF16")
    base = "bfloat16" if cuda else "float32"
    return dict(gate_path=gate_path, base=base, master="float32",
                autocast=base if cuda else None,
                matmul_tf32=bool(cuda and torch.backends.cuda.matmul.allow_tf32),
                local_tf32=False if gate_path in ("P2", "P3") else None,
                multiply=base if gate_path == "P0" else "float32",
                projection="float32" if gate_path == "P2" else base,
                delta_projection={"P3": "float32", "P3BF": "bfloat16"}.get(gate_path))


def provenance(device, model_dir, gate_path):
    manifest = data_manifest()
    if not manifest["files"] or not all(f["ok"] for f in manifest["files"]):
        raise ValueError("中文题库 SHA-256 校验失败")
    return dict(precision=precision_info(device, gate_path), environment=env_info(device, model_dir),
                source_sha256=source_hashes(), model_sha256=model_hashes(model_dir),
                data_manifest=manifest)


def load_chinese_splits():
    import corpus

    train, dev, test = corpus.load()
    sizes = (len(train), len(dev), len(test))
    if sizes != EXPECTED_SPLIT_SIZES:
        raise AssertionError(f"中文 LogiQA 划分数量异常: {sizes} != {EXPECTED_SPLIT_SIZES}")
    return train, dev, test


def data_manifest() -> dict:
    source_path = DATA_DIR / "source.json"
    source = json.loads(source_path.read_text(encoding="utf8"))
    files = []
    for rec in source["files"]:
        p = DATA_DIR / rec["file"]
        actual = sha256_file(p) if p.exists() else None
        files.append(
            dict(file=rec["file"], bytes=rec["bytes"], expected_sha256=rec["sha256"],
                 actual_sha256=actual, ok=actual == rec["sha256"])
        )
    return dict(index=f"QwenLogic/data/source.json", files=files,
                eval_index_sha256=sha256_file(EVAL_INDEX))


def _autocast_or_null(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _new_param_names(net: nn.Module) -> list[str]:
    return [name for name, _ in net.named_parameters() if not name.startswith("base.")]


# ---------------------------------------------------------------------- 前向工具
@torch.no_grad()
def _sample_batch(rows, tok, device):
    items, _, _ = make_batches(rows[:16], tok, device)
    if not items:
        raise RuntimeError("无法构造开发集样本批次")
    x, end, ix = items[0]
    return x, end, ix


@torch.no_grad()
def _native_logits_from_model(lm, x, ends):
    """原生 Qwen3 前向在 ends 位置的 FP32 选项 logits（与 extract.extract 同一读出）。"""
    out = lm.model(input_ids=x, use_cache=False).last_hidden_state
    rows = torch.arange(x.shape[0], device=x.device)
    last = out[rows, ends]
    return last.float() @ lm.lm_head.weight[32:36].float().T


@torch.no_grad()
def build_native_dev_reference(lm, dev_rows, tok, device) -> Path:
    """生成/复用未微调原生模型在开发集的原生参考分数（缓存到新实验目录）。"""
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    path = REFERENCE_DIR / "dev_native.npz"
    ids = np.array([str(r["example_id"]) for r in dev_rows])
    gold = np.array([r["answer"] for r in dev_rows], dtype=np.int64)
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            if a["ids"].tolist() == ids.tolist() and a["gold"].tolist() == gold.tolist():
                return path
    items, y, _ = make_batches(dev_rows, tok, device)
    z = torch.empty((len(y), 4), device=device, dtype=torch.float32)
    for x, end, ix in items:
        z[ix] = _native_logits_from_model(lm, x, end)
    z = z.cpu().numpy().astype(np.float32)
    if not np.isfinite(z).all():
        raise AssertionError("原生开发集参考 logits 含非有限值")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, ids=ids, gold=gold, logits=z)
    tmp.replace(path)
    return path


def _equiv(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def _layer_call_counts(net, x, end, k) -> list[int]:
    layers = net.base.model.layers
    counts = [0] * len(layers)
    handles = []
    for i, layer in enumerate(layers):
        def hook(module, args, output, idx=i):
            counts[idx] += 1
        handles.append(layer.register_forward_hook(hook))
    try:
        with torch.no_grad():
            net(x, end, k)
    finally:
        for h in handles:
            h.remove()
    return counts


def _trace_stats(net, x, end, k):
    net.trace = []
    try:
        with torch.no_grad():
            net(x, end, k)
        trace = list(net.trace)
    finally:
        net.trace = None
    per_round = {}
    layer_ids = {}
    for rec in trace:
        per_round.setdefault(rec["round"], []).append(rec)
        layer_ids.setdefault(rec["layer"], set()).add(rec["layer_id"])
    return dict(
        calls=len(trace),
        rounds={
            str(t): dict(calls=len(v), bidir=sum(1 for r in v if r["bidirectional"]),
                         mask_dtypes=sorted({str(r["mask_dtype"]) for r in v}),
                         mask_shapes=sorted({str(r["mask"]) for r in v}))
            for t, v in sorted(per_round.items())
        },
        shared_layer_identity=all(len(s) == 1 for s in layer_ids.values()) and len(layer_ids) == 10,
        distinct_layers=len(layer_ids),
    )


# ---------------------------------------------------------------------- preflight
def run_preflight(run_id: str, model_dir: Path = MODEL_DIR, cpu: bool = False,
                  threads: int = 3, build_reference: bool = True) -> dict:
    _validate_run_id(run_id)
    torch.set_num_threads(threads)
    report = dict(run_id=run_id, environment=env_info(None, model_dir))

    # 1) 模型与数据文件存在性与散列
    manifest = json.loads((HERE.parent / "repo.json").read_text(encoding="utf8"))["Data"]["Files"]
    model_files = []
    for rec in manifest:
        p = Path(model_dir) / rec["Path"]
        ok_size = p.exists() and p.stat().st_size == rec["Size"]
        model_files.append(dict(path=rec["Path"], exists=p.exists(), size_ok=ok_size))
        if not p.exists():
            raise FileNotFoundError(f"缺少基座模型文件: {p}（请按 REPRODUCE.md 准备对话版 Qwen3-0.6B）")
    data_info = data_manifest()
    if not all(f["ok"] for f in data_info["files"]):
        raise AssertionError(f"中文题库文件校验失败: {data_info['files']}")

    device = select_device(cpu)
    tok, lm = load_tokenizer_and_model(model_dir, device)
    train, dev, test = load_chinese_splits()
    cfg = lm.config
    model_spec = dict(
        num_hidden_layers=cfg.num_hidden_layers,
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        vocab_size=cfg.vocab_size,
        max_position_embeddings=getattr(cfg, "max_position_embeddings", None),
        sliding_window=getattr(cfg, "sliding_window", None),
        tie_word_embeddings=getattr(cfg, "tie_word_embeddings", None),
        layer_types=list(getattr(cfg, "layer_types", [])),
        attention_implementation=getattr(cfg, "_attn_implementation", None),
    )
    assert model_spec["num_hidden_layers"] == 28
    assert model_spec["hidden_size"] == 1024
    assert model_spec["num_attention_heads"] == 16
    assert model_spec["num_key_value_heads"] == 8
    assert model_spec["head_dim"] == 128
    assert model_spec["sliding_window"] in (None, 0)
    assert all(t == "full_attention" for t in model_spec["layer_types"]) or not model_spec["layer_types"]
    base_n = sum(p.numel() for p in lm.parameters())
    assert base_n == 596049920, base_n

    from extract import prompt as extract_prompt

    prompt_text, _ = extract_prompt(dev[0], tok, (0, 1, 2, 3))
    template = tok.apply_chat_template(
        [dict(role="user", content="[REPLACE]")],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assistant_suffix = template.split("[REPLACE]")[1]
    # Qwen3 非 thinking 模式在 assistant 前缀写入空的 <think></think> 块，与 extract.prompt 一致
    assert prompt_text.endswith(assistant_suffix)
    assert "<think>\n\n</think>" in assistant_suffix
    prompt_checks = dict(
        prompt_suffix=prompt_text[-64:],
        assistant_suffix=assistant_suffix,
        thinking_disabled=True,
        uses_original_prompt=True,
    )

    report.update(
        device=str(device),
        gpu=env_info(device, model_dir).get("gpu"),
        model_spec=model_spec,
        model_files=model_files,
        data=data_info,
        data_sizes=dict(train=len(train), dev=len(dev), test=len(test)),
        base_params=base_n,
        prompt=prompt_checks,
    )
    print("preflight env", report["environment"]["torch"], report["environment"]["transformers"],
          device, report.get("gpu"), flush=True)

    checks = {}
    # 2) 各路线参数数目
    arm_params = {}
    for arm in ALL_ARMS:
        net = AttentionDamped(lm, arm)
        trainable = [p for p in net.parameters() if p.requires_grad]
        n = sum(p.numel() for p in trainable)
        expected = base_n + expected_new_params(arm, cfg.hidden_size, cfg.num_attention_heads)
        assert n == expected, (arm, n, expected)
        arm_params[arm] = dict(total=n, new=n - base_n)
        net.remove_gate_hooks()
        del net, trainable
    checks["arm_params"] = arm_params

    # 3) 小样本参考路径检查
    x, end, _ = _sample_batch(dev, tok, device)
    with torch.no_grad():
        native = _native_logits_from_model(lm, x, end)
    checks["sample_shape"] = list(x.shape)

    # 初始等价：条件为零、门值为 1 时对齐直接对照
    e0 = AttentionDamped(lm, "E0").eval()
    e3 = AttentionDamped(lm, "E3").eval()
    with torch.no_grad():
        e0_1, e0_3 = e0(x, end, 1), e0(x, end, 3)
        e3_1, e3_3 = e3(x, end, 1), e3(x, end, 3)
    equiv = {
        "E3_K1_vs_E0_K1": _equiv(e3_1, e0_1),
        "E0_K3_effect": _equiv(e0_3, e0_1),
    }
    nets = {"E4": (e0_1, e0_3), "E5": (e3_1, e3_3), "E6": (e0_1, e0_3), "E7": (e3_1, e3_3)}
    for arm, (ref1, ref3) in nets.items():
        net = AttentionDamped(lm, arm).eval()
        with torch.no_grad():
            equiv[f"{arm}_K1"] = _equiv(net(x, end, 1), ref1)
            equiv[f"{arm}_K3"] = _equiv(net(x, end, 3), ref3)
        net.remove_gate_hooks()
        del net
    assert equiv["E3_K1_vs_E0_K1"] < 1e-4
    for key, val in equiv.items():
        if key != "E0_K3_effect":
            assert val < 1e-4, (key, val)
    checks["initial_equivalence"] = equiv

    # 4) 因果路径与原生前向对齐 + 双向显式参考
    e1 = AttentionDamped(lm, "E1").eval()
    e2 = AttentionDamped(lm, "E2").eval()
    with torch.no_grad():
        with e1.forced_mode("causal"):
            z_e1_c = e1(x, end, 1)
        z_e1 = e1(x, end, 1)
        with e2.forced_mode("causal"):
            z_e2_c = e2(x, end, 1)
        z_e2_1 = e2(x, end, 1)
        z_e2_3 = e2(x, end, 3)
        z_e1_repeat = e1(x, end, 1)
    z_e1_ref = reference_bidirectional_logits(e1, x, end, 1)
    z_e2_ref1 = reference_bidirectional_logits(e2, x, end, 1)
    z_e2_ref3 = reference_bidirectional_logits(e2, x, end, 3)
    causal_gap = {
        "E1_forced_causal_vs_native": _equiv(z_e1_c, native),
        "E2_forced_causal_vs_native": _equiv(z_e2_c, native),
    }
    ref_scale = max(1.0, float(z_e1_ref.abs().max()), float(z_e2_ref3.abs().max()))
    gap_vals = [
        _equiv(z_e1, z_e1_ref),
        _equiv(z_e2_1, z_e2_ref1),
        _equiv(z_e2_3, z_e2_ref3),
    ]
    # SDPA bf16 内核与显式 eager 参考的数值路径不同：记录绝对/相对差与同路径重复误差。
    # FP32 精确等价在 test_attention 的微型模型与真机 FP32 抽查中验证。
    rel_gap = max(gap_vals) / ref_scale
    bidir = {
        "E1_actual_vs_bidir_reference": gap_vals[0],
        "E2_K1_actual_vs_bidir_reference": gap_vals[1],
        "E2_K3_actual_vs_bidir_reference": gap_vals[2],
        "reference_max_abs_logit": ref_scale,
        "reference_relative_gap": rel_gap,
        "reference_tolerance_rel": 0.05,
        "repeat_max_diff": _equiv(z_e1, z_e1_repeat),
        "E1_bidir_vs_causal_effect": _equiv(z_e1, z_e1_c),
        "E2_K1_bidir_vs_causal_effect": _equiv(z_e2_1, z_e2_c),
        "E1_vs_E2_K1": _equiv(z_e1, z_e2_1),
    }
    for v in causal_gap.values():
        assert v < 0.05, causal_gap
    assert rel_gap < 0.05, bidir
    assert bidir["repeat_max_diff"] < 1e-4, bidir
    assert bidir["E1_bidir_vs_causal_effect"] > 1e-4, bidir
    assert bidir["E2_K1_bidir_vs_causal_effect"] > 1e-4, bidir
    checks["causal_gap"] = causal_gap
    checks["bidirectional_reference"] = bidir
    print("bidir reference gap", round(max(gap_vals), 4), "rel", round(rel_gap, 5),
          "repeat", bidir["repeat_max_diff"], flush=True)

    # 5) 路径与掩码作用域检查
    path = {}
    path["E3_K3_trace"] = _trace_stats(e3, x, end, 3)
    path["E2_K3_trace"] = _trace_stats(e2, x, end, 3)
    path["E0_K3_trace"] = _trace_stats(e0, x, end, 3)
    path["E3_K3_layer_calls"] = _layer_call_counts(e3, x, end, 3)
    path["E3_K1_layer_calls"] = _layer_call_counts(e3, x, end, 1)
    expected_calls_3 = [1] * 9 + [3] * 10 + [1] * 9
    assert path["E3_K3_layer_calls"] == expected_calls_3, path["E3_K3_layer_calls"]
    assert path["E3_K1_layer_calls"] == [1] * 9 + [1] * 10 + [1] * 9
    tr3 = path["E3_K3_trace"]
    assert tr3["calls"] == 30 and tr3["shared_layer_identity"] and tr3["distinct_layers"] == 10
    assert tr3["rounds"]["0"]["bidir"] == 0
    assert tr3["rounds"]["1"]["bidir"] == 10 and tr3["rounds"]["2"]["bidir"] == 10
    assert "None" in tr3["rounds"]["0"]["mask_dtypes"]
    assert "torch.bool" in tr3["rounds"]["1"]["mask_dtypes"]
    assert path["E2_K3_trace"]["rounds"]["0"]["bidir"] == 10
    assert path["E0_K3_trace"]["rounds"]["0"]["bidir"] == 0
    checks["path"] = path

    # 6) 开发集参考分数 + 初始因果 gap
    ref_path = None
    if build_reference:
        ref_path = build_native_dev_reference(lm, dev, tok, device)
        with np.load(ref_path, allow_pickle=False) as a:
            ref_z = torch.from_numpy(a["logits"]).to(device)
        dev_items, dev_y, _ = make_batches(dev, tok, device)
        e0_all = predict_budgets(e0, (dev_items, dev_y, 0), [1], device)[:, 0]
        gap = float((e0_all.float() - ref_z.float()).abs().max())
        assert gap < 0.05, f"初始 K=1 因果路径与原生参考差异过大: {gap}"
        checks["dev_native_gap"] = dict(max_abs_diff=gap, n=len(dev))
        checks["dev_reference"] = ref_path.resolve().relative_to(ROOT.resolve()).as_posix()
    report["checks"] = checks
    report["ok"] = True
    out_path = ATT_DIR / _validate_run_id(run_id) / "preflight.json"
    save_json(out_path, report)
    report["written_to"] = out_path.resolve().relative_to(ROOT.resolve()).as_posix()
    print("preflight OK", json.dumps(
        dict(gap=checks.get("dev_native_gap"), causal=checks["causal_gap"],
             bidir=checks["bidirectional_reference"], trace=tr3), ensure_ascii=False), flush=True)
    print("saved", out_path, flush=True)
    return report


# ---------------------------------------------------------------------- 训练
def _scheduler(opt, total: int):
    warm = max(1, int(HYPER["warmup_frac"] * total))

    def factor(i):
        if i < warm:
            return (i + 1) / warm
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


@torch.no_grad()
def _copy_master_weights(net, p, master):
    if net.use_gate:
        # E6/E7 的 FP32 门控排在 BF16 底座前，避开 CUDA 混合精度 foreach 回写错误。
        for param, source in zip(p, master, strict=True):
            param.copy_(source)
    else:
        torch._foreach_copy_(p, master)


def _micro_update(net, bs, y, b, k, budget, size, device, p, master, opt, sch,
                  new_param_names=None, collect_grads=False):
    x, end, ix = bs[b]
    opt.zero_grad(set_to_none=True)
    net.zero_grad(set_to_none=True)
    num = 0.0
    for start in range(0, len(ix), size):
        sel = slice(start, start + size)
        with _autocast_or_null(device):
            z = net(x[sel], end[sel], k)
            val = loss(z, y[ix[sel]]).sum() / len(ix)
        batch_loss = float(val.detach())
        if not math.isfinite(batch_loss):
            raise FloatingPointError("微批损失非有限，停止更新")
        val.backward()
        num += batch_loss * len(ix)
    grads = None
    if collect_grads and new_param_names:
        grads = {}
        named = dict(net.named_parameters())
        for name in new_param_names:
            g = named[name].grad
            grads[name] = 0.0 if g is None else float(g.abs().max())
    with torch.no_grad():
        for v, f in zip(p, master, strict=True):
            f.grad = v.grad.float() if v.grad is not None else None
            v.grad = None
    grad = torch.nn.utils.clip_grad_norm_(master, HYPER["grad_clip"], error_if_nonfinite=True)
    opt.step()
    sch.step()
    _copy_master_weights(net, p, master)
    # 立即释放 FP32 主梯度，避免显存峰值在后续反向/验证阶段叠加
    opt.zero_grad(set_to_none=True)
    return num, float(grad), grads


def _build_training_state(net, arm, seed, run_id, device, base_n, train_tokens,
                          smoke, micro_scale, provenance_info, short=False):
    spec = ARM_SPECS[arm]
    named_p = [(n, v) for n, v in net.named_parameters() if v.requires_grad]
    p = [v for _, v in named_p]
    n_params = sum(v.numel() for v in p)
    expected = base_n + expected_new_params(arm, net.hidden_size, net.num_heads)
    if n_params != expected:
        raise AssertionError(f"参数量断言失败: {n_params} != {expected}")
    master = [nn.Parameter(v.detach().float().clone()) for v in p]
    device_type = device.type
    fused = device_type == "cuda"
    opt = torch.optim.AdamW(
        master,
        lr=HYPER["lr"],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=HYPER["weight_decay"],
        fused=fused,
    )
    new_names = _new_param_names(net)
    config = dict(
        run_id=run_id,
        arm=arm,
        seed=seed,
        smoke=bool(smoke or short),  # 旧版报告也必须排除短跑
        short=bool(short), gate_path=net.gate_path,
        precision=provenance_info["precision"],
        source_sha256=provenance_info["source_sha256"],
        model_sha256=provenance_info["model_sha256"],
        mode=spec["mode"],
        use_condition=spec["condition"],
        use_gate=spec["gate"],
        single=spec["single"],
        arm_spec=spec,
        budgets=arm_budgets(arm),
        selection_budget=1 if spec["single"] else 3,
        params=int(n_params),
        base_params=int(base_n),
        new_params=int(n_params - base_n),
        new_param_names=new_names,
        trainable_tensors=len(p),
        hyperparameters=dict(HYPER, micro_scale=micro_scale, microbatch_token_budget=MICRO_TOKEN_BUDGET,
                             budget_sampling="uniform 1..4 per batch" if not spec["single"] else "uniform 1..4 for partition, execute K=1",
                             optimizer_fused=bool(fused)),
        data=dict(train=12126, dev=1562, test=1594, train_tokens=int(train_tokens),
                  manifest=provenance_info["data_manifest"]),
        config_path="config.json",
        environment=provenance_info["environment"],
    )
    return p, master, opt, config, new_names


def _micro_size(x, budget, micro_scale):
    raw = max(1, MICRO_TOKEN_BUDGET[budget] // x.shape[1])
    return max(1, int(raw * micro_scale))


def _epoch_batches(n, rng, budget_rng):
    ids = list(range(n))
    rng.shuffle(ids)
    return [(b, budget_rng.randint(1, 4)) for b in ids]


@torch.no_grad()
def _gate_probe(net, ds, device, update):
    """在固定训练样本上独立比较门值干预和重复运行噪声，不影响后续训练。"""
    k = 1 if net.single else 3
    was_training = net.training
    original = net.gate_logits.detach().clone() if net.use_gate else None
    gates = (2 * torch.sigmoid(original.float()[:k]) if original is not None
             else torch.ones(k, 10, net.num_heads, device=device))
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        try:
            net.eval()
            learned = predict_budgets(net, ds, [k], device)[:, 0].float()
            repeat = predict_budgets(net, ds, [k], device)[:, 0].float()
            if original is not None:
                net.gate_logits.zero_()
            fixed = predict_budgets(net, ds, [k], device)[:, 0].float()
        finally:
            if original is not None:
                net.gate_logits.copy_(original)
            net.train(was_training)
    if not all(torch.isfinite(t).all() for t in (gates, learned, repeat, fixed)):
        raise FloatingPointError("门控干预出现非有限值")
    diff = learned - fixed
    noise = float((learned - repeat).abs().max())
    effect = float(diff.abs().max())
    return dict(update=update, k=k, n=len(learned), gate_values=gates.cpu().tolist(),
                gate_min=float(gates.min()), gate_max=float(gates.max()),
                bf16_nonunit=int((gates.bfloat16() != 1).sum()),
                max_abs_diff=effect, repeat_max_abs_diff=noise, above_noise=effect > noise,
                changed=int((learned.argmax(-1) != fixed.argmax(-1)).sum()))


def _smoke(arm, seed, run_id, outdir, lm, device, bs, y, valid_ds, micro_scale, train_tokens,
           gate_path, model_dir, provenance_info, short=False):
    net = AttentionDamped(lm, arm, gate_path=gate_path).to(device)
    base_n = sum(p.numel() for p in lm.parameters())
    p, master, opt, config, new_names = _build_training_state(
        net, arm, seed, run_id, device, base_n, train_tokens, True, micro_scale, provenance_info, short
    )
    initial_new = {n: v.detach().clone() for n, v in net.named_parameters() if n in new_names}
    total = 32 if short else 2
    schedule_steps = len(bs) * HYPER["epochs"] if short else total
    sch = _scheduler(opt, schedule_steps)
    if not short:
        torch.manual_seed(seed)
    batches = _epoch_batches(len(bs), random.Random(seed), random.Random(2026 + seed))
    if len(batches) < total:
        raise ValueError(f"训练批次数不足 {total}")
    config["schedule_steps"] = schedule_steps
    config["probe_split"] = "train" if short else "dev"
    if short:
        config["probe_indices"] = list(range(len(valid_ds[1])))
    save_json(outdir / "config.json", config)
    probes = []
    label = "short" if short else "smoke"
    history = []
    grads_seen = {}
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    net.train()
    if short:
        probes.append(_gate_probe(net, valid_ds, device, 0))
    for j, (b, scheduled) in enumerate(batches[:total]):
        x, end, ix = bs[b]
        budget = scheduled if short else (1, 4)[j]
        lr = opt.param_groups[0]["lr"]
        k = budget if not ARM_SPECS[arm]["single"] else 1
        size = _micro_size(x, budget, micro_scale)
        nloss, grad_norm, grads = _micro_update(
            net, bs, y, b, k, budget, size, device, p, master, opt, sch,
            new_param_names=new_names, collect_grads=True,
        )
        if grads:
            for name, value in grads.items():
                grads_seen[name] = max(value, grads_seen.get(name, 0.0))
        if short and j + 1 in (1, 8, 16, 32):
            probes.append(_gate_probe(net, valid_ds, device, j + 1))
        batch_rows = len(ix)
        history.append(dict(update=j + 1, batch=b, scheduled_budget=budget, k=k,
                            microbatch_size=size, batch_rows=int(batch_rows),
                            loss=nloss / batch_rows, lr=lr, grad_norm=grad_norm, new_grad_max=grads))
        print(label, "update", j + 1, "k", k, "loss", round(nloss / batch_rows, 4),
              "grad", round(grad_norm, 3), flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else 0.0

    new_delta = {}
    for n, v in net.named_parameters():
        if n in initial_new:
            new_delta[n] = float((v.detach().float() - initial_new[n]).abs().max())
    if new_names:
        if not all(grads_seen.get(n, 0) > 0 for n in new_names):
            raise AssertionError(f"新增参数未获得非零梯度: {grads_seen}")
        if not all(math.isfinite(v) and v > 0 for v in new_delta.values()):
            raise AssertionError(f"新增参数未更新: {new_delta}")

    eval_budgets = [1] if net.single else ([3] if short else [1, 4])
    net.eval()
    with torch.no_grad():
        z_before = predict_budgets(net, valid_ds, eval_budgets, device).float().cpu()
    if not torch.isfinite(z_before).all():
        raise FloatingPointError("重载前出现非有限 logits")
    save_state(net, outdir / "best.pt")

    # 释放优化器状态，重新加载一份底座做严格重载核对
    del sch, opt, master, p
    net.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _, lm2 = load_tokenizer_and_model(model_dir, device)
    fresh = AttentionDamped(lm2, arm, gate_path=gate_path).to(device).eval()
    state = torch.load(outdir / "best.pt", map_location="cpu", weights_only=True)
    keys_match = set(state.keys()) == set(fresh.state_dict().keys())
    if not keys_match:
        raise AssertionError("冒烟检查点与模型 state_dict 键不一致")
    fresh.load_state_dict(state, strict=True)
    del state
    with torch.no_grad():
        z_after = predict_budgets(fresh, valid_ds, eval_budgets, device).float().cpu()
    reload_diff = float((z_before - z_after).abs().max())
    if not math.isfinite(reload_diff) or reload_diff > 0.01:
        raise AssertionError(f"重载后 logits 不一致: max_diff={reload_diff}")
    fresh.remove_gate_hooks()
    net.remove_gate_hooks()
    del fresh, lm2, z_before, z_after
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_meta = dict(
        arm=arm, seed=seed, run_id=run_id, smoke=True, params=config["params"],
        base_params=config["base_params"], new_params=config["new_params"],
        updates=total, chosen=None if short else 1, history=history,
        short=short, gate_path=gate_path, gate_probes=probes, schedule_steps=schedule_steps,
        checkpoint_sha256=sha256_file(outdir / "best.pt"),
        total_seconds=round(seconds, 3),
        peak_gib=peak, reload_max_diff=reload_diff, state_dict_keys_match=keys_match,
        new_param_grads=grads_seen, new_param_delta=new_delta,
        eval_budgets=eval_budgets, micro_scale=micro_scale,
    )
    train_meta["config_sha256"] = sha256_file(outdir / "config.json")
    train_meta[f"{label}_seconds"] = train_meta["total_seconds"]
    save_json(outdir / "train.json", train_meta)
    print(label, "DONE", arm, "reload_diff", reload_diff, "peak", peak, "new_delta", new_delta, flush=True)
    return train_meta


def train_arm(arm: str, seed: int, run_id: str, smoke: bool = False,
              micro_scale: float = 1.0, cpu: bool = False, threads: int = 3,
              model_dir: Path = MODEL_DIR, gate_path: str = "P0", short: bool = False) -> dict:
    validate_gate_path(arm, gate_path)
    if short and smoke:
        raise ValueError("--short 与 --smoke 不能同时使用")
    if arm not in ARM_SPECS:
        raise ValueError(f"未知实验路线: {arm}")
    if not (0 < micro_scale <= 1.0):
        raise ValueError("micro_scale 需在 (0, 1] 之间")
    outdir = run_dir(run_id, arm, seed)
    # 原子占用组目录，避免两个训练进程同时通过空目录检查。
    outdir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)

    torch.manual_seed(seed)
    random.seed(seed)
    device = select_device(cpu)
    if device.type == "cuda":
        total_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        # 原始微批配置在 RTX 5090 32 GiB 上峰值约 22.9 GiB；小显存卡统一降低微批并保持批次梯度累积。
        # 本机 15.92 GiB 卡实测 micro_scale=0.2 峰值约 12.0 GiB；24 GiB 卡建议 <=0.5。
        if total_gib < 20.0 and micro_scale > 0.25:
            raise RuntimeError(
                f"当前显存 {total_gib:.1f} GiB 小于 20 GiB，请对所有配对组统一使用 "
                f"--micro-scale <= 0.25（本机 15.92 GiB 建议 0.2），以保持有效批次一致并避免卡死。"
            )
        if total_gib < 26.0 and micro_scale > 0.5:
            raise RuntimeError(
                f"当前显存 {total_gib:.1f} GiB 小于 26 GiB，请对所有配对组统一使用 "
                f"--micro-scale <= 0.5（32 GiB 卡可用默认 1.0），以保持有效批次一致。"
            )
    provenance_info = provenance(device, model_dir, gate_path)
    tok, lm = load_tokenizer_and_model(Path(model_dir), device)
    base_n = sum(p.numel() for p in lm.parameters())
    train, dev, test = load_chinese_splits()
    bs, y, nt = make_batches(train, tok, device)
    valid_ds = make_batches(train[:64] if short else dev, tok, device)
    print(
        "start", arm, "seed", seed, "device", device, "base", base_n,
        "batches", len(bs), "tokens", nt, "smoke", smoke, "short", short, "gate_path", gate_path, "micro", micro_scale, flush=True
    )

    if smoke or short:
        return _smoke(arm, seed, run_id, outdir, lm, device, bs, y, valid_ds, micro_scale, nt,
                      gate_path, model_dir, provenance_info, short=short)

    net = AttentionDamped(lm, arm, gate_path=gate_path).to(device)
    p, master, opt, config, new_names = _build_training_state(
        net, arm, seed, run_id, device, base_n, nt, False, micro_scale, provenance_info
    )
    save_json(outdir / "config.json", config)
    initial_new = {n: v.detach().clone() for n, v in net.named_parameters() if n in new_names}
    epoch_count = HYPER["epochs"]
    total = len(bs) * epoch_count
    sch = _scheduler(opt, total)
    rng = random.Random(seed)
    budget_rng = random.Random(2026 + seed)
    single = ARM_SPECS[arm]["single"]
    selection_k = config["selection_budget"]
    best = (-1, -1e9)
    chosen = None
    history = []
    total_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print("updates", total, "params", config["params"], "new", config["new_params"],
          "selection_k", selection_k, flush=True)

    for ep in range(1, epoch_count + 1):
        net.train()
        batches = _epoch_batches(len(bs), rng, budget_rng)
        hist = [0] * 5
        num = 0.0
        layercost = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rows_seen = 0
        for j, (b, budget) in enumerate(batches):
            x, end, ix = bs[b]
            rows_seen += len(ix)
            k = budget if not single else 1
            hist[k] += 1
            layercost += int(x.numel()) * (28 + 10 * (k - 1))
            size = _micro_size(x, budget, micro_scale)
            nloss, grad_norm, _ = _micro_update(net, bs, y, b, k, budget, size, device, p, master, opt, sch)
            num += nloss
            if j in (0, 9, len(batches) - 1) or j % 80 == 79:
                print(
                    ep, j, k, "loss", round(num / rows_seen, 4),
                    "grad", round(grad_norm, 3),
                    "mem", round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0,
                    "sec", round(time.perf_counter() - t0, 1), flush=True
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        total_seconds += seconds
        net.eval()
        devz = predict_budgets(net, valid_ds, [selection_k], device)
        if not torch.isfinite(devz).all():
            raise FloatingPointError("开发集出现非有限 logits")
        met = score(devz[:, 0], valid_ds[1])
        q = (met["correct"], -met["nll"])
        selected = q > best
        if selected:
            best = q
            chosen = ep
            save_state(net, outdir / "best.pt")
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else 0.0
        record = dict(epoch=ep, budget_hist=hist, layer_tokens=layercost,
                      loss=num / len(y), dev=met, seconds=round(seconds, 3),
                      peak=peak, selected=bool(selected))
        history.append(record)
        train_meta = dict(
            arm=arm, seed=seed, run_id=run_id, smoke=False, short=False, gate_path=gate_path,
            params=config["params"], base_params=config["base_params"],
            new_params=config["new_params"], updates=ep * len(bs), train_tokens=int(nt),
            selection_k=selection_k, chosen=chosen, history=history,
            micro_scale=micro_scale, total_seconds=round(total_seconds, 3), peak_gib=peak,
            device=str(device),
        )
        save_json(outdir / "train.json", train_meta)
        print("epoch", record, flush=True)

    new_delta = {}
    for n, v in net.named_parameters():
        if n in initial_new:
            new_delta[n] = float((v.detach().float() - initial_new[n]).abs().max())
    if new_names and not all(math.isfinite(v) and v > 0 for v in new_delta.values()):
        raise AssertionError(f"新增参数未更新: {new_delta}")
    train_meta["new_param_delta"] = new_delta
    train_meta["checkpoint_sha256"] = sha256_file(outdir / "best.pt")
    train_meta["config_sha256"] = sha256_file(outdir / "config.json")
    save_json(outdir / "train.json", train_meta)
    print("DONE", arm, seed, "chosen", chosen, "seconds", round(total_seconds, 1),
          "peak", peak, flush=True)
    return train_meta


# ---------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--arm", choices=ALL_ARMS)
    p.add_argument("--seed", type=int, default=42)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--short", action="store_true", help="正式配方的前 32 次更新，仅用于诊断")
    p.add_argument("--gate-path", choices=GATE_PATHS, default="P0")
    p.add_argument("--micro-scale", type=float, default=1.0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--skip-reference", action="store_true")
    a = p.parse_args()

    if a.preflight:
        if a.gate_path != "P0":
            p.error("原生预检只支持 P0，其他精度路径请使用 --smoke 或 --short")
        run_preflight(a.run_id, a.model_dir, a.cpu, a.threads,
                      build_reference=not a.skip_reference)
        return
    if not a.arm:
        p.error("训练需要 --arm；或使用 --preflight")
    train_arm(a.arm, a.seed, a.run_id, smoke=a.smoke, micro_scale=a.micro_scale,
              cpu=a.cpu, threads=a.threads, model_dir=a.model_dir, gate_path=a.gate_path, short=a.short)


if __name__ == "__main__":
    main()
