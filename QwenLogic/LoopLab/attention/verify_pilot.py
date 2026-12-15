"""只读复核阶段 A 单种子开发集结果。仅需 NumPy，不加载模型。"""
import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attention_report as report

MODES = dict(B0="causal", E0="causal", E1="full", E2="full", E3="hybrid")
PARAMS = 596049920


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} 实际 {actual!r}，预期 {expected!r}")


def fields(label, obj, **expected):
    for key, value in expected.items():
        check(f"{label}.{key}", obj[key], value)


def manifest(index_hash):
    source = "QwenLogic/data/source.json"
    files = json.loads((report.ROOT / source).read_text("utf8"))["files"]
    return dict(index=source, eval_index_sha256=index_hash, files=[
        dict(file=f["file"], bytes=f["bytes"], expected_sha256=f["sha256"],
             actual_sha256=f["sha256"], ok=True) for f in files])


def verify_cell(path, cell, arm, seed, run_id, data):
    cfg, train, ev = cell["config"], cell["train"], cell["eval"]
    if not train or not ev:
        raise ValueError(f"{path} 缺少 train.json 或 eval_dev.json")
    budgets = report.ARM_BUDGETS[arm]
    single = budgets == [1]
    k = 1 if single else 3
    common = dict(arm=arm, seed=seed, run_id=run_id, params=PARAMS, new_params=0)
    spec = dict(mode=MODES[arm], condition=False, gate=False, single=single)
    fields("config", cfg, **common, smoke=False, mode=MODES[arm], single=single,
           arm_spec=spec, use_condition=False, use_gate=False, base_params=PARAMS,
           new_param_names=[], selection_budget=k, budgets=budgets, data=data)
    hp = cfg["hyperparameters"].copy()
    sampling = "uniform 1..4 for partition, execute K=1" if single else "uniform 1..4 per batch"
    check("budget_sampling", hp.pop("budget_sampling"), sampling)
    fields("hyperparameters", hp, epochs=3, lr=1e-5, weight_decay=0.02, warmup_frac=0.06,
           grad_clip=1.0, optimizer="AdamW", schedule="cosine", dtype="bfloat16",
           loss="CE+0.5*Brier", microbatch_token_budget=[0, 7600, 5400, 4200, 3500])
    env = {key: value for key, value in cfg["environment"].items()
           if key not in ("timestamp", "command")}
    for key in ("python", "torch", "transformers", "numpy", "model_dir", "device", "git"):
        if not env.get(key):
            raise ValueError(f"缺少训练环境字段 {key}")
    # 同型号单卡并行训练时仅忽略物理 GPU UUID，仍逐项比较设备与软件信息。
    if env["device"] == "cuda":
        gpu = env["gpu"]
        if not gpu["name"] or not gpu["total_memory_gib"]:
            raise ValueError("缺少 GPU 型号或显存")
        visible = env.get("visible_devices_env")
        if gpu["count"] == 1 and re.fullmatch(
                r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", visible or "", re.I):
            env["visible_devices_env"] = "GPU-<uuid>"
    fields("train", train, **common, smoke=False, base_params=PARAMS, updates=801,
           train_tokens=data["train_tokens"], selection_k=k, micro_scale=hp["micro_scale"],
           device=env["device"], new_param_delta={})
    fields("eval_dev", ev, **common, split="dev", n=data["dev"], budgets=budgets,
           eval_index_sha256=data["manifest"]["eval_index_sha256"],
           checkpoint_sha256=report._file_sha256(path / "best.pt"),
           validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=budgets))
    check("latency", sorted(ev["latency"]), list(map(str, budgets)))
    history = train["history"]
    check("epoch 数", len(history), hp["epochs"])
    rng = random.Random(2026 + seed)
    best = None
    for epoch, record in enumerate(history, 1):
        hist = [0] * 5
        for _ in range(267):
            hist[1 if single else rng.randint(1, 4)] += 1
        dev = record["dev"]
        fields("dev", dev, n=data["dev"])
        score = (dev["correct"], -dev["nll"])
        selected = best is None or score > best
        fields(f"epoch {epoch}", record, epoch=epoch, budget_hist=hist, selected=selected)
        if selected:
            best, chosen = score, epoch
    check("chosen", train["chosen"], chosen)
    dev, result = history[chosen - 1]["dev"], cell["per_budget"][k]
    check("correct", dev["correct"], result["correct"])
    # 训练用 FP32，报告用 FP64，允许末位舍入差异。
    for key, tol in (("pct", 1.01e-4), ("nll", 2.01e-6), ("brier", 2.01e-6)):
        if not math.isclose(dev[key], result[key], rel_tol=0, abs_tol=tol):
            raise ValueError(f"epoch {chosen} {key} 与独立评测不符")
    return hp, env, [r["layer_tokens"] for r in history]


def verify(run_id="pilot01", seed=42, base_dir=report.ATT_DIR):
    root = Path(base_dir) / run_id
    rows = report.index_rows("dev")
    check("dev 题数", len(rows), 1562)
    groups = np.array([r["stem_group"] for r in rows])
    digest = report._file_sha256(report.INDEX)
    data = dict(train=12126, dev=len(rows), test=1594, train_tokens=2492412,
                manifest=manifest(digest))
    cells, costs = {}, {}
    for arm in MODES:
        try:
            cell = report._load_cell(root, arm, seed, "dev", run_id, rows)
            hp, env, cost = verify_cell(root / arm / f"s{seed}", cell, arm, seed, run_id, data)
            if not cells:
                reference_hp, reference_env = hp, env
            check("训练超参数", hp, reference_hp)
            check("训练环境", env, reference_env)
            check("同预算层 token 数", cost, costs.setdefault(len(cell["budgets"]), cost))
            cells[arm] = cell
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{arm} {exc}") from exc

    summary = json.loads((root / "summary.json").read_text("utf8"))
    arms = summary["arms"]
    check("arms", sorted(arms), sorted(MODES))
    fields("summary", summary, run_id=run_id, split="dev", n=len(rows), seeds=[seed],
           baseline="B0", stems=len(np.unique(groups)), budgets={a: cells[a]["budgets"] for a in arms})
    fields("validation", summary["validation"], index_sha256=digest, ids_match=True,
           gold_match=True, budget_order_checked=True, finite=True)
    scores = {}
    with (root / "predictions.csv").open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp)
        check("表头", next(reader, None), "split id seed arm K gold pred correct".split())
        for arm in arms:
            cell = cells[arm]
            train, ev = cell["train"], cell["eval"]
            latency = {k: v["ms_per_sample"] for k, v in ev["latency"].items()}
            fields(arm, summary["resources"][arm], chosen_epoch=[train["chosen"]],
                   updates=[801], params=PARAMS, new_params=0, budgets=cell["budgets"],
                   train_seconds_mean=train["total_seconds"], train_peak_gib=train["peak_gib"],
                   eval_ms_per_sample=latency, eval_peak_gib=ev["peak_gib"])
            metrics = {}
            for k, m in cell["per_budget"].items():
                scores[arm, k] = m
                metrics[str(k)] = dict(n=len(rows), pct=m["pct"], nll=m["nll"], brier=m["brier"],
                                       correct_each=[m["correct"]], seed_pct=[m["pct"]])
                for row, pred, hit in zip(rows, m["pred"], m["hits"]):
                    expected = ["dev", row["example_id"], str(seed), arm, str(k),
                                "ABCD"[row["answer"]], "ABCD"[pred], str(int(hit))]
                    check(f"predictions.csv 行 {reader.line_num + 1}", next(reader, None), expected)
            check(f"{arm} metrics", summary["metrics"][arm], metrics)
        check("predictions.csv 多余行", next(reader, None), None)

    paired = {}
    for a, ka, b, kb in report._comparison_candidates(arms):
        if a not in cells or b not in cells:
            continue
        label = f"{a}@K{ka} - {b}@K{kb}"
        x, y = scores[a, ka], scores[b, kb]
        result = report.paired_compare(x["hits"][None], y["hits"][None], groups,
                                       x["pred"][None], y["pred"][None])
        check(label, summary["paired"][label], result)
        paired[label] = dict(result, label=label, a=a, ka=ka, b=b, kb=kb)
    check("paired", sorted(summary["paired"]), sorted(paired))
    check("comparisons 数量", len(summary["comparisons"]), len(paired))
    by_label = {c["label"]: c for c in summary["comparisons"]}
    for label, expected in paired.items():
        check(f"comparisons {label}", by_label[label], expected)
    return paired["E3@K3 - E0@K3"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="pilot01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-dir", type=Path, default=report.ATT_DIR)
    args = parser.parse_args()
    try:
        main = verify(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile) as error:
        parser.exit(1, f"复核未通过，{error}\n")
    print(f"{args.run_id} s{args.seed} 五组 dev 复核通过。E3 − E0 (K=3) "
          f"{main['pp']:+.4f} pp，改对 {main['fixed'][0]}，改错 {main['spoiled'][0]}。")
