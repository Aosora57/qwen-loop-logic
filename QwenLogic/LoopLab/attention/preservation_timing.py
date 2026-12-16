"""Uniform dev42 timing, read-only checkpoints. From LoopLab:
../../.venv/bin/python ../RecurStudy/run_on_card.py 4 attention/preservation_timing.py --run-id ttime01 --seed 42
"""
import argparse
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import re
import subprocess
import sys

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from attention import decision_train as dt, preserve_train, residual_preserve, short_joint, transfer_train
from rank_audit import require, read, sha, write
from verify_decision import match
import corpus
import gpu_policy

SOURCES = dict(B0=("decision01", "B0"), T1A=("transfer01", "S4J"), T1B=("transfer01", "S4A"),
               T1C=("t101", "T1C"), T1D=("t101", "T1D"), T4C=("t401", "T4C"), T4P=("t401", "T4P"),
               **{arm: ("t201", arm) for arm in ("T2A", "T2B", "T2C", "T3F")})
REPEATS = 2
BATCHES = 36


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def card():
    require(getattr(gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py 3 or 4")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid),
            "Expected one explicit GPU UUID")
    listing = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=index,uuid,memory.free",
                                       "--format=csv,noheader,nounits"], text=True)
    rows = [[v.strip() for v in line.split(",")] for line in listing.splitlines() if line.strip()]
    require(len(rows) == 1 and len(rows[0]) == 3 and rows[0][0] in ("3", "4"), "Expected physical GPU 3 or 4")
    index = int(rows[0][0])
    require(gpu_policy.physical_uuid(index, rows) == uuid, "Launcher UUID mismatch")
    return dict(physical_index=index, uuid=uuid, free_mib=int(rows[0][2]), utc=now())


def destination(run, seed):
    require(seed == 42 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run)
            and run not in {"reference", *(v[0] for v in SOURCES.values())}, "Expected a new run and seed 42")
    root = dt.tr.ATT_DIR/run
    if root.exists() or root.resolve() != root:
        raise FileExistsError(root)
    return root


def model(lm, arm):
    if arm == "B0":
        return dt.Decision(lm, arm)
    if arm in ("T1A", "T1B"):
        return transfer_train.backbone(lm, SOURCES[arm][1])
    if arm in short_joint.ARMS:
        return short_joint.ShortJoint(lm, arm)
    if arm in residual_preserve.ARMS:
        return residual_preserve.Residual(lm, arm)
    return preserve_train.backbone(lm, arm)


def provenance(info, arm):
    precision, files = info["precision"].copy(), info["source_sha256"].copy()
    paths = []
    if arm.startswith("T1"):
        paths.append("transfer_train.py")
        if arm in short_joint.ARMS:
            paths.append("short_joint.py")
    elif arm in residual_preserve.ARMS:
        paths.extend(("frozen_sweep.py", "residual_preserve.py"))
        precision.update(residual="float32", residual_add="float32")
    elif arm in preserve_train.ARMS:
        files.update(preserve_train.source_hashes(arm))
    for name in paths:
        path = HERE/name
        files[str(path.relative_to(dt.tr.ROOT))] = sha(path)
    return dict(info, precision=precision, source_sha256=files)


def archive(arm, seed, spec, rows, info, base_hashes):
    run, source_arm = SOURCES[arm]
    folder = dt.tr.run_dir(run, source_arm, seed)
    require(folder.resolve() == folder, "Source directory is a symlink")
    cfg, train, ev = [read(folder/name) for name in ("config.json", "train.json", "eval_dev.json")]
    for obj in (cfg, train, ev):
        match(obj, run_id=run, arm=source_arm, seed=seed, deterministic=True, head="letter")
    match(cfg, **spec, arm_spec=spec, gate_path="P0", short=False, smoke=False, mode="causal")
    dt._check_provenance(cfg, info)
    require(dt._evaluation_path(cfg, folder) == "P0", "Invalid checkpoint or gate path")
    match(train, selection_k=spec["selection_budget"], updates=801 if arm == "B0" or arm.startswith("T1") else 267)
    require(1 <= train["chosen"] <= len(train["history"]) and train["history"][train["chosen"]-1]["selected"],
            "Invalid selected epoch")
    hashes = {name: sha(folder/name) for name in ("train.json", "eval_dev.json", "dev.npz")}
    # _evaluation_path has streamed config.json and best.pt and compared both digests with train.json.
    hashes.update({"config.json": train["config_sha256"], "best.pt": train["checkpoint_sha256"]})
    match(ev, checkpoint_sha256=hashes["best.pt"], config_sha256=hashes["config.json"],
          split="dev", n=len(rows), budgets=spec["budgets"], eval_index_sha256=sha(dt.tr.EVAL_INDEX),
          precision=info["precision"], source_sha256=info["source_sha256"], model_sha256=info["model_sha256"],
          validation=dict(ids_match=True, gold_match=True, budget_order=spec["budgets"], finite=True))
    if arm != "B0":
        match(ev, train_sha256=hashes["train.json"], dev_sha256=hashes["dev.npz"])
    if arm in preserve_train.ARMS or arm in residual_preserve.ARMS:
        for obj in (cfg, train, ev):
            match(obj["initialization"], run_id="decision01", arm="B0", seed=seed, sha256=base_hashes)
    with np.load(folder/"dev.npz", allow_pickle=False) as data:
        ids, gold, z = data["ids"], data["gold"], data["logits"]
    require(ids.shape == gold.shape == (len(rows),) and gold.dtype.kind in "iu" and z.dtype == np.float32,
            "Invalid dev array types")
    dt.validate_score_arrays(ids, gold, z, rows, spec["budgets"])
    return folder/"best.pt", {k: z[:, j] for j, k in enumerate(spec["budgets"])}, hashes


def measure(net, ds, expected, arm):
    primary = net.spec["selection_budget"]
    budgets = sorted({primary, 1, 2} & set(net.spec["budgets"]))
    require(primary in budgets and 1 in budgets and set(expected) == set(net.spec["budgets"]), "Invalid budgets")
    padded = sum(x.numel() for x, _, _ in ds[0])
    width = 10 if arm in ("T1A", "T1B") else 4
    results = {}
    for k in budgets:
        depth = 28+width*(k-1)
        results[str(k)] = dict(primary=k == primary, depth=depth, layer_tokens=padded*depth,
                               valid_layer_tokens=ds[2]*depth, samples=[])
    for i in range(REPEATS):
        for k in (budgets if i % 2 == 0 else reversed(budgets)):
            started = now()
            z, tm = dt.predict(net, ds, k, timed=True)
            finished = now()
            require(tm["batch_count"] == BATCHES and tm["seconds"] > 0 and tm["ms_per_sample"] > 0
                    and (ds[1].device.type == "cpu" or tm["peak_gib"] > 0), "Invalid timing")
            require(np.array_equal(z.cpu().numpy(), expected[k]), f"{arm} K{k} dev replay mismatch")
            del z
            results[str(k)]["samples"].append(dict(**tm, repeat=i+1, start_utc=started, end_utc=finished,
                                                  exact_logits=True))
    for item in results.values():
        samples = item["samples"]
        item.update(ms_per_sample=float(np.mean([t["ms_per_sample"] for t in samples])),
                    peak_gib=max(t["peak_gib"] for t in samples))
    return results


def render(records):
    first, last = records["B0"], list(records.values())[-1]
    card_info = first["card"]
    lines = [f"# 保留单遍对照的统一计时 · {first['run_id']}", "",
             f"物理卡 {card_info['physical_index']}，{first['environment']['gpu']['name']}，UUID {card_info['uuid']}。",
             f"UTC {first['start_utc']} 至 {last['end_utc']}。种子 42，开发集 1,562 题，36 批。",
             "", "同卡逐组严格重载，每个预算从输入独立前向。首轮按预算升序，第二轮降序。"
             "每次先用首批预热并同步，再统计全量延迟。每次得分均与原始 dev.npz 逐值相同。"
             "时间不含加载、预热或逐值校验。显存为两次 PyTorch 分配峰值的最大值。"
             "层 token 含右填充，未把低秩投影折算为整层。卡上其他负载可能影响延迟。",
             "", "|组别|来源|预算|主预算|第一次毫秒/题|第二次毫秒/题|均值毫秒/题|峰值 GiB|层数|层 token|",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm, rec in records.items():
        for k, t in rec["latency"].items():
            times = "|".join(f"{v['ms_per_sample']:.4f}" for v in t["samples"])
            lines.append(f"|{arm}|{rec['source_run']}/{rec['source_arm']}|K{k}|{'是' if t['primary'] else ''}|"
                         f"{times}|{t['ms_per_sample']:.4f}|{t['peak_gib']:.3f}|{t['depth']}|{t['layer_tokens']}|")
    return "\n".join(lines)+"\n"


def run(run_id, seed):
    root = destination(run_id, seed)
    gpu = card()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    device = dt.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected single CUDA GPU")
    info = dt.provenance(device, dt.ARMS["B0"])
    match(info["environment"], visible_devices_env=gpu["uuid"])
    index = dt.index_rows("dev")
    keep = {row["example_id"] for row in index}
    require(len(keep) == len(index) == 1562, "Invalid dev index")
    dev = [r for r in corpus.raw("dev") if str(r["example_id"]) in keep]
    dt.check_dev(dev)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    ds = dt.make_batches(dev, tok, device)
    require(len(ds[0]) == BATCHES and ds[2] == 323547 and sum(x.numel() for x, _, _ in ds[0]) == 328887
            and ds[1].cpu().tolist() == [row["answer"] for row in index], "Changed batching")
    records = {}
    for arm, (src_run, src_arm) in SOURCES.items():
        current = provenance(info, arm)
        net = model(lm, arm).to(device)
        checkpoint, expected, hashes = archive(arm, seed, net.spec, index, current,
                                                records.get("B0", {}).get("source_sha256"))
        dt.reload_model(net, checkpoint).requires_grad_(False)
        start = now()
        latency = measure(net, ds, expected, arm)
        records[arm] = dict(run_id=run_id, arm=arm, seed=seed, source_run=src_run, source_arm=src_arm,
                            source_sha256=hashes, script_sha256=sha(Path(__file__)), split="dev", n=len(index),
                            index_sha256=sha(dt.tr.EVAL_INDEX), card=gpu, start_utc=start, end_utc=now(),
                            precision=current["precision"], environment=current["environment"],
                            primary=net.spec["selection_budget"], warmup_batches=1, repeats=REPEATS, latency=latency)
        print(arm, "exact", {k: t["ms_per_sample"] for k, t in latency.items()}, flush=True)
        del net
        gc.collect()
    root.mkdir(parents=True, exist_ok=False)
    for arm, rec in records.items():
        out = root/arm/f"s{seed}"
        out.mkdir(parents=True)
        write(out/"summary.json", rec)
    out = root/"reports"/f"dev{seed}"
    out.mkdir(parents=True)
    with (out/"report.md").open("x", encoding="utf8") as fp:
        fp.write(render(records))
    print(out/"report.md", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int, choices=[42], default=42)
    run(**vars(p.parse_args()))
