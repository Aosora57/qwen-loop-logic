"""CPU 端实验报告：校验题号/标签/预算轴，生成配对表、置信区间与错误转移表。

只依赖 Python 标准库与 NumPy，不导入 torch/transformers。
读取 仓库根目录/.local/attention/<run_id>/<arm>/s<seed>/ 下的 config.json、train.json、
eval_<split>.json 与 <split>.npz，在 <run_id>/ 或新的 --output-dir 写出 summary.json、predictions.csv、report.md。
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ATT_DIR = ROOT / ".local" / "attention"
INDEX = HERE / "data" / "eval_index.csv"

# 每条路线主分数数组的预算轴顺序；单遍 D=1，循环 D=4（K=1,2,3,4）
ARM_BUDGETS = {
    "B0": [1],
    "E0": [1, 2, 3, 4],
    "E1": [1],
    "E2": [1, 2, 3, 4],
    "E3": [1, 2, 3, 4],
    "E4": [1, 2, 3, 4],
    "E5": [1, 2, 3, 4],
    "E6": [1, 2, 3, 4],
    "E7": [1, 2, 3, 4],
}
ARM_DESC = {
    "B0": "独立单遍，因果",
    "E0": "循环，因果",
    "E1": "独立单遍，双向",
    "E2": "循环，全程双向",
    "E3": "循环，首轮因果后续双向",
    "E4": "循环，因果 + 轮次条件",
    "E5": "循环，渐进双向 + 轮次条件",
    "E6": "循环，因果 + 头门控",
    "E7": "循环，渐进双向 + 轮次条件 + 头门控",
}


# ---------------------------------------------------------------------- 输入校验
def index_rows(split: str, index_path: Path | None = None) -> list[dict]:
    """按 eval_index.csv 的顺序读取某划分的题号、标签和题干分组。"""
    path = Path(index_path) if index_path is not None else INDEX
    rows = []
    with path.open(encoding="utf-8", newline="") as fp:
        for item in csv.DictReader(fp):
            if item["split"] == split:
                rows.append(
                    dict(
                        example_id=str(item["id"]),
                        answer="ABCD".index(item["gold"]),
                        stem_group=int(item["stem_group"]),
                    )
                )
    if not rows:
        raise ValueError(f"eval_index 中没有划分 {split!r}")
    return rows


def validate_score_arrays(ids, gold, logits, expected, budgets, arm=None):
    """严格核对题号顺序、标签、预算轴顺序与数值有限性，错配即抛 ValueError。"""
    ids = [str(x) for x in np.asarray(ids).reshape(-1).tolist()]
    gold = [int(x) for x in np.asarray(gold).reshape(-1).tolist()]
    if not expected:
        raise ValueError("期望题单为空")
    if len(ids) != len(expected):
        raise ValueError(f"题号数量不匹配: {len(ids)} != {len(expected)}")
    if ids != [r["example_id"] for r in expected]:
        raise ValueError("题号顺序与 eval_index 不一致")
    if gold != [r["answer"] for r in expected]:
        raise ValueError("标签与 eval_index 不一致")
    arr = np.asarray(logits)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"logits 形状必须为 [N, D, 4]，实际 {arr.shape}")
    if arr.shape[0] != len(ids):
        raise ValueError(f"logits 样本轴不匹配: {arr.shape[0]} != {len(ids)}")
    budgets = [int(x) for x in budgets]
    if arm is not None:
        if arm not in ARM_BUDGETS:
            raise ValueError(f"未知路线: {arm}")
        if budgets != ARM_BUDGETS[arm]:
            raise ValueError(f"{arm} 预算顺序必须为 {ARM_BUDGETS[arm]}，实际 {budgets}")
    if arr.shape[1] != len(budgets):
        raise ValueError(f"预算轴长度 {arr.shape[1]} 与预算列表 {budgets} 不一致")
    if not np.isfinite(arr).all():
        raise ValueError("logits 含非有限值")
    return True


# ---------------------------------------------------------------------- 指标与配对
def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def metrics_for_logits(z: np.ndarray, gold: np.ndarray) -> dict:
    """对 [N, 4] 选项 logits 计算准确率、NLL 与 Brier。"""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(gold, dtype=np.int64)
    if z.ndim != 2 or z.shape[1] != 4 or len(y) != len(z):
        raise ValueError("metrics_for_logits 输入形状异常")
    p = _softmax(z)
    pred = z.argmax(axis=-1)
    hits = pred == y
    p_true = p[np.arange(len(y)), y]
    nll = float(-np.log(np.clip(p_true, 1e-24, None)).mean())
    onehot = np.eye(4, dtype=np.float64)[y]
    brier = float(((p - onehot) ** 2).sum(axis=-1).mean())
    return dict(
        n=int(len(y)),
        correct=int(hits.sum()),
        pct=round(float(hits.mean() * 100.0), 4),
        nll=round(nll, 6),
        brier=round(brier, 6),
        hits=hits,
        pred=pred,
    )


def paired_compare(hits_a: np.ndarray, hits_b: np.ndarray, groups: np.ndarray,
                   pred_a: np.ndarray | None = None, pred_b: np.ndarray | None = None) -> dict:
    """沿用 analyze.paired 的题干分组配对 bootstrap（10,000 次，种子 62194）。"""
    sys.path.insert(0, str(HERE))
    from analyze import paired as paired_bootstrap

    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"命中矩阵形状必须一致且为 [种子, 题目]: {a.shape} vs {b.shape}")
    g = np.asarray(groups, dtype=np.int64)
    if len(g) != a.shape[1]:
        raise ValueError("分组数组长度与题目数不一致")
    if g.min() < 0:
        raise ValueError("分组编号必须非负")
    # 保证分组编号连续，避免 analyze.paired 中 bincount 出现零大小组
    if len(np.unique(g)) != int(g.max()) + 1:
        g = np.unique(g, return_inverse=True)[1]
    result = paired_bootstrap(a, b, g)
    result["unchanged_correct_by_seed"] = (a & b).sum(axis=1).tolist()
    result["unchanged_wrong_by_seed"] = (~a & ~b).sum(axis=1).tolist()
    if pred_a is not None and pred_b is not None:
        pa = np.asarray(pred_a)
        pb = np.asarray(pred_b)
        if pa.shape != pb.shape:
            raise ValueError("预测数组形状不一致")
        changed = pa != pb
        result["answer_change_rate"] = round(float(changed.mean() * 100.0), 4)
        result["answer_change_by_seed"] = (changed.mean(axis=1) * 100.0).round(4).tolist()
    else:
        result["answer_change_rate"] = None
        result["answer_change_by_seed"] = None
    return result


# ---------------------------------------------------------------------- 报告组装
def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_arms() -> list[str]:
    return list(ARM_BUDGETS)


def _load_cell(run_root: Path, arm: str, seed: int, split: str, run_id: str, expected):
    sdir = run_root / arm / f"s{seed}"
    cfg_path = sdir / "config.json"
    npz_path = sdir / f"{split}.npz"
    if not cfg_path.exists():
        raise FileNotFoundError(f"缺少配置: {cfg_path}")
    if not npz_path.exists():
        raise FileNotFoundError(f"缺少 {split} 分数文件: {npz_path}")
    config = json.loads(cfg_path.read_text(encoding="utf8"))
    if config.get("arm") != arm or int(config.get("seed", -1)) != seed or config.get("run_id") != run_id:
        raise ValueError(f"配置与路径不一致: {cfg_path}")
    if config.get("smoke") or config.get("short"):
        raise ValueError(f"冒烟或短跑结果不得进入正式报告: {cfg_path}")
    budgets = [int(x) for x in config.get("budgets", [])]
    if budgets != ARM_BUDGETS[arm]:
        raise ValueError(f"{arm} 配置预算轴异常: {budgets}")
    with np.load(npz_path, allow_pickle=False) as a:
        if not {"ids", "gold", "logits"}.issubset(set(a.files)):
            raise ValueError(f"{npz_path} 缺少 ids/gold/logits")
        ids, gold, logits = a["ids"], a["gold"], a["logits"]
    if ids.shape != gold.shape or ids.ndim != 1 or gold.dtype.kind not in "iu":
        raise ValueError(f"题号或标签格式不符: {npz_path}")
    validate_score_arrays(ids, gold, logits, expected, budgets, arm=arm)
    gold_y = np.array([r["answer"] for r in expected], dtype=np.int64)
    per_budget = {}
    for j, k in enumerate(budgets):
        per_budget[k] = metrics_for_logits(logits[:, j, :], gold_y)
    train_meta = None
    tpath = sdir / "train.json"
    if tpath.exists():
        train_meta = json.loads(tpath.read_text(encoding="utf8"))
    eval_meta = None
    epath = sdir / f"eval_{split}.json"
    if epath.exists():
        eval_meta = json.loads(epath.read_text(encoding="utf8"))
    if any(m and (m.get("smoke") or m.get("short")) for m in (train_meta, eval_meta)):
        raise ValueError(f"冒烟或短跑不可汇总: {sdir}")
    return dict(config=config, train=train_meta, eval=eval_meta, per_budget=per_budget,
                budgets=budgets, npz_path=npz_path)


def _expect(obj, **fields):
    for key, value in fields.items():
        if key not in obj or obj[key] != value:
            raise ValueError(f"{key} 与预期不一致")


def _environment(env):
    # 训练和评测分配到同型号的不同物理卡，代码版本另按实际文件摘要比对。
    _expect(env, device="cuda", cuda_available=True)
    _expect(env["gpu"], count=1)
    if not env["gpu"]["name"] or not env["gpu"]["total_memory_gib"]:
        raise ValueError("缺少 GPU 型号或显存")
    return {key: env[key] for key in ("platform", "python", "torch", "transformers", "numpy",
                                     "torch_cuda", "torch_hip", "model_dir", "gpu", "device")}


def _verify_history(train, cell, seed, k, n):
    history = train["history"]
    if len(history) != 3:
        raise ValueError("训练未完成三轮")
    rng = random.Random(2026 + seed)
    best = None
    for epoch, row in enumerate(history, 1):
        hist = [0] * 5
        for _ in range(267):
            hist[1 if k == 1 else rng.randint(1, 4)] += 1
        dev = row["dev"]
        _expect(dev, n=n)
        score = (dev["correct"], -dev["nll"])
        selected = best is None or score > best
        _expect(row, epoch=epoch, budget_hist=hist, selected=selected)
        if selected:
            best, chosen = score, epoch
    _expect(train, chosen=chosen)
    dev, metrics = history[chosen - 1]["dev"], cell["per_budget"][k]
    _expect(dev, correct=metrics["correct"])
    # 训练期 FP32 归约与报告 FP64 归约可能在最后一位舍入不同。
    for key, tol in (("pct", 1.01e-4), ("nll", 2.01e-6), ("brier", 2.01e-6)):
        if not math.isclose(dev[key], metrics[key], abs_tol=tol, rel_tol=0):
            raise ValueError(f"选中 epoch 与重载评测 {key} 不一致")
    return [row["layer_tokens"] for row in history]


def _interventions(folder, cell, hashes):
    path = folder / "interventions.json"
    if not path.exists():
        return None
    cfg = cell["config"]
    probe = json.loads(path.read_text("utf8"))
    _expect(probe, arm=cfg["arm"], seed=cfg["seed"], run_id=cfg["run_id"], split="dev",
            n=cfg["data"]["dev"], k=3, gate_path=cfg["gate_path"], precision=cfg["precision"])
    _expect(probe["sha256"], **hashes)
    results = probe["results"]
    original = cell["per_budget"][3]
    _expect(results["original"], **{k: original[k] for k in ("correct", "pct", "nll", "brier")},
            changed=0, max_abs_logit_change=0)
    _expect(probe, repeat_max_abs_logit_error=results["repeat"]["max_abs_logit_change"])
    variants = {"original", "repeat"}
    if cfg["use_gate"]:
        variants.update(("gate_one", "gate_mean", "gate_reverse"))
    if cfg["use_condition"]:
        variants.update(("condition_zero", "condition_reverse"))
    if set(results) != variants:
        raise ValueError("干预项目与配置不一致")
    for result in results.values():
        _expect(result, n=original["n"], correct=original["correct"] + result["fixed"] - result["spoiled"])
        if not all(math.isfinite(result[key]) and result[key] >= 0 for key in
                   ("fixed", "spoiled", "pct", "nll", "brier", "max_abs_logit_change")):
            raise ValueError("干预指标无效")
        if not (0 <= result["fixed"] + result["spoiled"] <= result["changed"] <= original["n"]):
            raise ValueError("干预换答数不一致")
    return results


def _validate_precision(cells, split, run_id, n, index_sha):
    """Validate a rectangular selection of a precision run before any report writes."""
    if split != "dev" or n != 1562:
        raise ValueError("门控精度实验只汇总完整开发集")
    files = json.loads((HERE.parent / "repo.json").read_text("utf8"))["Data"]["Files"]
    model = {r["Path"]: r["Sha256"] for r in files}
    data_files = json.loads((HERE.parent / "data/source.json").read_text("utf8"))["files"]
    manifest = dict(index="QwenLogic/data/source.json", eval_index_sha256=index_sha, files=[
        dict(file=f["file"], bytes=f["bytes"], expected_sha256=f["sha256"],
             actual_sha256=f["sha256"], ok=True) for f in data_files])
    source_files = ("attention_train.py", "attention_model.py", "attention_masks.py", "common.py",
                    "inner.py", "../RecurStudy/core.py", "../extract.py", "../corpus.py")
    source = {str((HERE / f).resolve().relative_to(ROOT)): _file_sha256(HERE / f) for f in source_files}
    shared, paths, interventions, artifacts = {}, {}, {}, {}
    for (arm, seed), cell in cells.items():
        folder = cell["npz_path"].parent
        cfg, train, ev = cell["config"], cell["train"], cell["eval"]
        try:
            if not train or not ev:
                raise ValueError("缺少训练或独立评测记录")
            path = cfg["gate_path"]
            if path not in ("P0", "P1", "P2", "P3", "P3BF") or (arm == "B0" and path != "P0"):
                raise ValueError("无效精度路径")
            if arm != "B0" and path != shared.setdefault("loop_path", path):
                raise ValueError("配对精度路径不一致")
            gate, condition = arm in ("E6", "E7"), arm in ("E4", "E5", "E7")
            mode = "full" if arm in ("E1", "E2") else "hybrid" if arm in ("E3", "E5", "E7") else "causal"
            single = ARM_BUDGETS[arm] == [1]
            k = 1 if single else 3
            new = 640 * gate + 12288 * condition
            common = dict(arm=arm, seed=seed, run_id=run_id, gate_path=path,
                          params=596049920 + new, new_params=new)
            names = (["gate_logits"] if gate else []) + (
                ["step_embed.weight", "budget_embed.weight", "remaining_embed.weight"] if condition else [])
            _expect(cfg, **common, base_params=596049920, smoke=False, short=False, selection_budget=k,
                    new_param_names=names, use_gate=gate, use_condition=condition, mode=mode, single=single,
                    arm_spec=dict(mode=mode, gate=gate, condition=condition, single=single),
                    budgets=ARM_BUDGETS[arm], source_sha256=source, model_sha256=model)
            _expect(cfg["data"], train=12126, dev=n, test=1594, train_tokens=2492412, manifest=manifest)
            precision = cfg["precision"]
            _expect(precision, gate_path=path, base="bfloat16", autocast="bfloat16", master="float32",
                    matmul_tf32=shared.setdefault("tf32", precision["matmul_tf32"]),
                    local_tf32=None if path == "P0" else False,
                    multiply="bfloat16" if path == "P0" else "float32",
                    projection="float32" if path == "P2" else "bfloat16",
                    delta_projection={"P3": "float32", "P3BF": "bfloat16"}.get(path))
            paths[arm] = precision
            hp = cfg["hyperparameters"].copy()
            sampling = "uniform 1..4 for partition, execute K=1" if single else "uniform 1..4 per batch"
            _expect(hp, epochs=3, budget_sampling=sampling, dtype="bfloat16", optimizer="AdamW",
                    lr=1e-5, weight_decay=0.02, warmup_frac=0.06, grad_clip=1.0, schedule="cosine",
                    loss="CE+0.5*Brier", microbatch_token_budget=[0, 7600, 5400, 4200, 3500])
            del hp["budget_sampling"]
            env = _environment(cfg["environment"])
            if hp != shared.setdefault("hp", hp) or env != shared.setdefault("env", env):
                raise ValueError("超参数或训练环境不一致")
            if _environment(ev["environment"]) != env:
                raise ValueError("评测环境与训练不一致")
            common.update(device="cuda", config_sha256=_file_sha256(folder / "config.json"))
            _expect(train, **common, updates=801, short=False, smoke=False, base_params=596049920,
                    selection_k=k, micro_scale=hp["micro_scale"], train_tokens=cfg["data"]["train_tokens"])
            delta = train["new_param_delta"]
            if set(delta) != set(names) or any(not (0 < v < math.inf) for v in delta.values()):
                raise ValueError("新增参数未更新")
            _expect(ev, **common, split=split, n=n, budgets=cell["budgets"], precision=precision,
                    source_sha256=source, model_sha256=model, eval_index_sha256=index_sha,
                    validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=cell["budgets"]))
            costs = _verify_history(train, cell, seed, k, n)
            if costs != shared.setdefault((seed, k), costs):
                raise ValueError("同种子同预算的层 token 数不同")
            digest = _file_sha256(folder / "best.pt")
            _expect(train, checkpoint_sha256=digest)
            _expect(ev, checkpoint_sha256=digest)
            hashes = {"best.pt": digest, "config.json": common["config_sha256"], "eval_index.csv": index_sha}
            hashes.update({f: _file_sha256(folder / f) for f in ("train.json", "eval_dev.json", "dev.npz")})
            artifacts.setdefault(arm, {})[str(seed)] = hashes
            results = _interventions(folder, cell, hashes)
            if results:
                interventions.setdefault(arm, {})[str(seed)] = results
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{folder} 校验失败，{exc}") from exc
    return dict(paths=paths, interventions=interventions, artifact_sha256=artifacts,
                source_sha256=source, model_sha256=model,
                environment=shared["env"], hyperparameters=shared["hp"])


def _comparison_candidates(arms) -> list[tuple]:
    core = [
        ("E3", 3, "E0", 3),
        ("E3", 3, "B0", 1),
        ("E1", 1, "B0", 1),
        ("E2", 3, "E1", 1),
        ("E2", 1, "E1", 1),
        ("E2", 3, "E0", 3),
        ("E3", 3, "E2", 3),
        ("E4", 3, "E0", 3),
        ("E5", 3, "E3", 3),
        ("E5", 3, "E4", 3),
        ("E6", 3, "E0", 3),
        ("E7", 3, "E5", 3),
        ("E7", 3, "E3", 3),
    ]
    out = list(core)
    for a in arms:
        if ARM_BUDGETS[a] == [1]:
            continue
        out.append((a, 3, a, 1))
        out.append((a, 4, a, 1))
        if "B0" in arms:
            out.append((a, 3, "B0", 1))
            out.append((a, 1, "B0", 1))
    # 去重并保持顺序
    seen, uniq = set(), []
    for item in out:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def build_report(run_id: str, split: str = "dev", seeds=(42,), arms=None,
                 baseline: str = "B0", base_dir: Path | None = None, output_dir: Path | None = None):
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds 不能为空或重复")
    root_dir = Path(base_dir) if base_dir is not None else ATT_DIR
    run_root = root_dir / run_id
    if not run_root.is_dir():
        raise FileNotFoundError(f"找不到 run_id 目录: {run_root}")
    if arms is None:
        arms = [a for a in ARM_BUDGETS if (run_root / a).is_dir()]
    arms = list(arms)
    if len(set(arms)) != len(arms):
        raise ValueError("路线不能重复")
    if not arms:
        raise ValueError("没有可汇总的实验路线")
    for arm in arms:
        if arm not in ARM_BUDGETS:
            raise ValueError(f"未知路线: {arm}")
    if baseline not in ARM_BUDGETS:
        raise ValueError(f"未知基线: {baseline}")

    destination = Path(output_dir) if output_dir is not None else run_root
    if output_dir is not None and destination.exists():
        raise FileExistsError(f"请指定新的报告目录，已存在 {destination}")
    expected = index_rows(split)
    groups = np.array([r["stem_group"] for r in expected], dtype=np.int64)
    cells = {}
    for arm in arms:
        for seed in seeds:
            cells[(arm, seed)] = _load_cell(run_root, arm, seed, split, run_id, expected)

    index_sha = _file_sha256(INDEX)
    precision = None
    if any(any(key in cell["config"] for key in ("gate_path", "precision", "short", "source_sha256",
                                                 "model_sha256")) or "gate_path" in (cell["train"] or {})
           for cell in cells.values()):
        precision = _validate_precision(cells, split, run_id, len(expected), index_sha)

    # 逐个路线 × 预算汇总：先各种子判分，再取均值
    metrics = {}
    hits = {}
    preds = {}
    for arm in arms:
        budgets = ARM_BUDGETS[arm]
        metrics[arm] = {}
        hits[arm] = {}
        preds[arm] = {}
        for k in budgets:
            ms = [cells[(arm, s)]["per_budget"][k] for s in seeds]
            metrics[arm][str(k)] = dict(
                n=ms[0]["n"],
                pct=round(float(np.mean([m["pct"] for m in ms])), 4),
                nll=round(float(np.mean([m["nll"] for m in ms])), 6),
                brier=round(float(np.mean([m["brier"] for m in ms])), 6),
                correct_each=[int(m["correct"]) for m in ms],
                seed_pct=[float(m["pct"]) for m in ms],
            )
            hits[arm][k] = np.stack([m["hits"] for m in ms], axis=0)
            preds[arm][k] = np.stack([m["pred"] for m in ms], axis=0)

    # 配对比较
    comparisons = []
    paired = {}
    for a, ka, b, kb in _comparison_candidates(arms):
        if a not in arms or b not in arms:
            continue
        if ka not in ARM_BUDGETS[a] or kb not in ARM_BUDGETS[b]:
            continue
        label = f"{a}@K{ka} - {b}@K{kb}"
        comp = paired_compare(hits[a][ka], hits[b][kb], groups, preds[a][ka], preds[b][kb])
        comp.update(label=label, a=a, ka=ka, b=b, kb=kb)
        comparisons.append(comp)
        paired[label] = {k: v for k, v in comp.items() if k not in ("label", "a", "ka", "b", "kb")}

    # 资源与延迟（如存在 train/eval 元数据）
    resources = {}
    for arm in arms:
        cs = [cells[(arm, s)]["config"] for s in seeds]
        params = [int(c["params"]) for c in cs]
        new_params = [int(c.get("new_params", params[i] - int(c.get("base_params", 0)))) for i, c in enumerate(cs)]
        trains = [cells[(arm, s)]["train"] for s in seeds]
        evals = [cells[(arm, s)]["eval"] for s in seeds]
        chosen = [int(t["chosen"]) for t in trains if t and t.get("chosen") is not None]
        seconds = [float(t["total_seconds"]) if "total_seconds" in t else
                   float(sum(h["seconds"] for h in t.get("history", [])))
                   for t in trains if t]
        peaks = [float(t.get("peak_gib", 0.0)) for t in trains if t]
        lat = {}
        for k in ARM_BUDGETS[arm]:
            vals = []
            for e in evals:
                if e and str(k) in e.get("latency", {}):
                    vals.append(float(e["latency"][str(k)]["ms_per_sample"]))
            if vals:
                lat[str(k)] = round(float(np.mean(vals)), 4)
        eval_peaks = [float(e.get("peak_gib", 0.0)) for e in evals if e]
        resources[arm] = dict(
            params=params[0] if len(set(params)) == 1 else params,
            new_params=new_params[0] if len(set(new_params)) == 1 else new_params,
            updates=[int(t["updates"]) for t in trains if t and "updates" in t],
            chosen_epoch=chosen,
            train_seconds_mean=round(float(np.mean(seconds)), 3) if seconds else None,
            train_peak_gib=max(peaks) if peaks else None,
            eval_ms_per_sample=lat,
            eval_peak_gib=max(eval_peaks) if eval_peaks else None,
            budgets=ARM_BUDGETS[arm],
        )

    summary = dict(
        run_id=run_id,
        split=split,
        n=len(expected),
        stems=int(len(np.unique(groups))),
        seeds=seeds,
        arms=arms,
        baseline=baseline,
        budgets={arm: ARM_BUDGETS[arm] for arm in arms},
        validation=dict(
            index="QwenLogic/LoopLab/data/eval_index.csv",
            index_sha256=index_sha,
            ids_match=True,
            gold_match=True,
            budget_order_checked=True,
            finite=True,
        ),
        metrics=metrics,
        paired=paired,
        comparisons=comparisons,
        resources=resources,
        generated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        notes=[
            "单种子结果仅作描述性筛选；置信区间仅反映题干抽样波动，不涵盖全部训练随机性。",
            "不同路线始终使用同一题单顺序；配对 bootstrap 先对种子取均值再按题干分组抽样 10,000 次。",
        ],
    )

    if precision:
        summary["precision"] = precision
        summary["validation"]["precision_pairing_checked"] = True
        summary["notes"].append("同一路线各预算独立评测。跨路径比较包含计算精度差异，门控效应看 E6 − E0 和 E7 − E5。")
    if output_dir is not None:
        destination.mkdir(parents=True, exist_ok=False)
    elif precision and any((destination / f).exists() for f in ("summary.json", "predictions.csv", "report.md")):
        raise FileExistsError("已有精度报告，请用 --output-dir 指定新目录")

    # summary.json
    sum_path = destination / "summary.json"
    tmp = sum_path.with_name(sum_path.name + ".part")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(sum_path)

    # predictions.csv
    pred_path = destination / "predictions.csv"
    tmp = pred_path.with_name(pred_path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split", "id", "seed", "arm", "K", "gold", "pred", "correct"])
        letters = np.array(list("ABCD"))
        for arm in arms:
            ids_e = [r["example_id"] for r in expected]
            gold_e = letters[[r["answer"] for r in expected]]
            for s in seeds:
                for k in ARM_BUDGETS[arm]:
                    m = cells[(arm, s)]["per_budget"][k]
                    pred_letters = letters[m["pred"]]
                    correct = m["hits"].astype(int)
                    for i in range(len(expected)):
                        writer.writerow([split, ids_e[i], s, arm, k, gold_e[i],
                                         pred_letters[i], int(correct[i])])
    tmp.replace(pred_path)

    # report.md
    lines = []
    lines.append(f"# 注意力实验报告 · run_id `{run_id}`")
    lines.append("")
    lines.append(
        f"划分 **{split}** · 题数 **{len(expected)}** · 题干组 **{len(np.unique(groups))}** · "
        f"种子 **{', '.join(map(str, seeds))}** · 路线 **{', '.join(arms)}**"
    )
    lines.append("")
    lines.append(
        "已按 `QwenLogic/LoopLab/data/eval_index.csv` 逐行核对题号顺序、标签与预算轴，"
        "分数组 `[N, D, 4]` 中 D 的顺序见配置。报告不含原题文本。"
    )
    lines.append("")

    def table(header, rows):
        body = ["| " + " | ".join(map(str, header)) + " |",
                "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
        body += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        lines.append("\n".join(body))
        lines.append("")

    if precision:
        lines.extend(["## 配对精度与门控", ""])
        rows = []
        for arm in arms:
            cfg = cells[arm, seeds[0]]["config"]
            p = precision["paths"][arm]
            gate = "可学习" if cfg["use_gate"] else "固定 1" if p["gate_path"] != "P0" else "无"
            rows.append([arm, p["gate_path"], gate, "有" if cfg["use_condition"] else "无",
                         p["autocast"], p["multiply"] if gate != "无" else "—",
                         p["projection"], p["delta_projection"] or "—"])
        table(["路线", "路径", "门值", "轮次编码", "自动混合精度", "逐头乘法", "输出投影", "增量投影"], rows)
        if precision["interventions"]:
            lines.extend(["## 同权重干预（dev K=3）", "",
                          "各行均与同组、同种子的原始门值及轮次编码比较。改对与改错按干预后的结果计。", ""])
            labels = dict(original="原始", repeat="重复", gate_one="门值置 1", gate_reverse="门值反序",
                          gate_mean="跨轮均值", condition_zero="编码置零", condition_reverse="编码反序")
            rows = []
            for arm, by_seed in precision["interventions"].items():
                for seed, variants in by_seed.items():
                    for variant, m in variants.items():
                        rows.append([arm, seed, labels[variant], m["pct"], m["nll"], m["brier"],
                                     m["fixed"], m["spoiled"], m["changed"], f"{m['max_abs_logit_change']:.6g}"])
            table(["路线", "种子", "干预", "准确率(%)", "NLL", "Brier", "改对", "改错", "换答", "最大分数差"], rows)

    lines.append("## 1　准确率与概率指标")
    lines.append("")
    rows = []
    for arm in arms:
        for k in ARM_BUDGETS[arm]:
            m = metrics[arm][str(k)]
            seeds_txt = " / ".join(f"{x:.2f}" for x in m["seed_pct"])
            rows.append([
                f"{arm}（{ARM_DESC.get(arm, '')}）", k, seeds_txt, f"{m['pct']:.2f}",
                f"{m['nll']:.3f}", f"{m['brier']:.3f}",
            ])
    table(["路线", "K", "各种子准确率(%)", "平均准确率(%)", "NLL", "Brier"], rows)

    lines.append("## 2　配对比较（题干分组 bootstrap，95% / 97.5% 区间）")
    lines.append("")
    rows = []
    for comp in comparisons:
        ci = comp["ci95"]
        ci975 = comp["ci975"]
        rows.append([
            comp["label"], f"{comp['pp']:+.4f}",
            f"[{ci[0]:+.2f}, {ci[1]:+.2f}]",
            f"[{ci975[0]:+.2f}, {ci975[1]:+.2f}]",
            " / ".join(f"{x:+.2f}" for x in comp["each"]),
            " / ".join(map(str, comp["fixed"])),
            " / ".join(map(str, comp["spoiled"])),
            f"{comp['answer_change_rate']:.2f}" if comp["answer_change_rate"] is not None else "",
        ])
    table(["比较", "净差(pp)", "95% CI", "97.5% CI", "各种子差(pp)", "改对", "改错", "答案变化率(%)"], rows)
    if len(seeds) == 1:
        lines.append("当前仅 1 个训练种子，以上仅作描述性筛选，不作为统计支持结论。")
        lines.append("")

    lines.append("## 3　错误转移明细（基线对照）")
    lines.append("")
    rows = []
    for comp in comparisons:
        if comp["b"] != baseline and comp["a"] != baseline:
            continue
        rows.append([
            comp["label"],
            " / ".join(map(str, comp["fixed"])),
            " / ".join(map(str, comp["spoiled"])),
            " / ".join(map(str, comp["unchanged_correct_by_seed"])),
            " / ".join(map(str, comp["unchanged_wrong_by_seed"])),
            f"{comp['answer_change_rate']:.2f}" if comp["answer_change_rate"] is not None else "",
        ])
    table(["比较", "改对", "改错", "保持正确", "保持错误", "答案变化率(%)"], rows)

    lines.append("## 4　资源与延迟")
    lines.append("")
    rows = []
    for arm in arms:
        r = resources[arm]
        lat = ", ".join(f"K{k}: {v:.2f}" for k, v in r["eval_ms_per_sample"].items()) or "—"
        chosen = " / ".join(map(str, r["chosen_epoch"])) if r["chosen_epoch"] else "—"
        rows.append([
            arm, r["params"], r["new_params"],
            " / ".join(map(str, r["updates"])) if r["updates"] else "—",
            chosen,
            f"{r['train_seconds_mean']:.1f}" if r["train_seconds_mean"] is not None else "—",
            f"{r['train_peak_gib']:.2f}" if r["train_peak_gib"] is not None else "—",
            lat,
            f"{r['eval_peak_gib']:.2f}" if r["eval_peak_gib"] is not None else "—",
        ])
    table(["路线", "可训练参数", "新增参数", "更新次数", "选中 epoch", "训练时间(s)",
           "训练峰值(GiB)", "推理延迟(ms/题)", "评测峰值(GiB)"], rows)
    lines.append("延迟由每个预算的完整前向独立预热并同步后计时，不共享前缀计时。")
    lines.append("")
    lines.append("## 5　说明")
    lines.append("")
    for note in summary["notes"]:
        lines.append(f"- {note}")
    lines.append("")

    rep_path = destination / "report.md"
    tmp = rep_path.with_name(rep_path.name + ".part")
    tmp.write_text("\n".join(lines), encoding="utf8")
    tmp.replace(rep_path)
    print(f"report written to {destination} (summary.json, predictions.csv, report.md)", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--baseline", default="B0")
    p.add_argument("--base-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, help="新建独立报告目录，已存在时拒绝写入")
    a = p.parse_args()
    build_report(a.run_id, a.split, a.seeds, a.arms, a.baseline, a.base_dir, a.output_dir)


if __name__ == "__main__":
    main()
