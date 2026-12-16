"""Post hoc U5 dev timing of the already frozen small-gap control."""
import argparse
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_routing as b
from verify_decision import ROOT, REPO, check, match, digest, read

PREPARED = "38d36ea0866454bca26638bb67339ffcdf7d77b7717e172f725a5300935c0646"
dt = b.dt


def gap_params():
    # Preserve U5's full timed feature/score pipeline. In each fold the
    # intercept is zero, scales are one and only minus the logit gap survives.
    return np.tile(np.r_[np.zeros(4), np.ones(4), 0., 0., -1., 0., 0.], (b.FOLDS, 1))


def measure(net, device, inputs, take):
    samples, z = b.measure(net, device, inputs, gap_params(), take)
    for result in (samples, z):
        result["gap"] = result.pop("ridge")
    return samples, z


def assess(z, archived, gold, inputs, take):
    lengths = inputs["pos"][:, -1]+1
    fold = inputs["fold"]
    ordered = np.sort(z["K1"].astype(float), axis=1)
    exact = b.select(ordered[:, -2]-ordered[:, -1], fold)
    check(np.array_equal(exact, take), "Unexpected gap mask")
    diff = b.verify_replay({**z, "ridge":z["gap"]}, archived, take)
    expected = np.where(take[:,None], archived[:,2], archived[:,0])
    scores = {k:b.rank.rank_scores(v, gold) for k,v in dict(z, offline=expected).items()}
    metrics = {k:dict(correct=int((v["rank"] == 1).sum()), **b.rank.metrics(v)) for k,v in scores.items()}
    costs = {k:b.cost(k, lengths) for k in b.METHODS[:3]}
    costs["gap"] = b.cost("ridge", lengths, take)
    changes = []
    for i in diff["rows"]:
        changes.append(dict(index=i, id=str(inputs["ids"][i]), gold=int(gold[i]),
                            offline=int(expected[i].argmax()), actual=int(z["gap"][i].argmax())))
    return dict(metrics=metrics, costs=costs, diff=diff, changes=changes,
                vs_offline=b.rank.transitions(scores["offline"], scores["gap"]),
                vs_k1=b.rank.transitions(scores["K1"], scores["gap"]))


def render(s):
    lines = ["# U5 · 低分差对照的事后补充计时", "",
             f"T1C 种子 42，物理卡 {s['card']['physical_index']}。仅开发集，低分差计时是查看结果后追加的次要分析。"
             "与同次测得的固定预算比较。未重新拟合或筛选配额。", "",
             "沿用 uroute01 的原序、题干五折和折内配额 32、31、31、31、31。"
             "用固定系数 (0,0,−1,0) 提取 K1 最高与次高 logit 差的负值，同分按原题序。"
             "每次完整运行 K1，计算全部四项特征，在 CPU 打分排序，按长度重组 156 题，"
             "从输入独立跑 K3 并拼接。计入这些步骤、必要传输和设备同步。"
             "输入已分词并驻留设备，排除加载、预热和计时后的核验。", "",
             "每法全量预热一次，四轮循环移位。所有固定预算得分逐值复现，每轮掩码与冻结的低分差对照一致。", "",
             "|方法|正确数|NLL|Brier|批数|填充层 token|逐轮毫秒/题|平均毫秒/题|峰值GiB|",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, values in s["samples"].items():
        m,c = s["metrics"][key],s["costs"][key]
        ms = [1000*v["seconds"]/b.N for v in values]
        detail = "、".join(f"{x:.4f}" for x in ms)
        lines.append(f"|{key}|{m['correct']}|{m['nll']:.5f}|{m['brier']:.5f}|{c['batches']}|{c['padded_layer_tokens']}|"
                     f"{detail}|{np.mean(ms):.4f}|{max(v['peak_gib'] for v in values):.3f}|")
    d,t = s["diff"],s["vs_offline"]
    lines.extend(["", f"离线归档拼接正确 {s['metrics']['offline']['correct']} 题。动态重组后 {d['logit_rows']} 题分数变化，"
                  f"最大绝对差 {d['max_abs']:.6g}。换答 {d['changed_answers']} 题，改对 {t['fixed']}，改错 {t['spoiled']}。"
                  "换答题号见 summary.json。", ""])
    return "\n".join(lines)


def run(run_id, source_run, seed):
    from attention.preservation_timing import card
    check(source_run == "uroute01" and seed == 42, "Only the frozen seed-42 gap control")
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id) and
          run_id not in (source_run, "u001", "t101", "reference"), "Use a separate timing run")
    folder = ROOT/run_id/"timing"/"s42"
    check(folder.resolve() == folder and not folder.exists(), "Need a fresh destination")
    root = ROOT/source_run
    check(digest(root/"prepared/summary.json") == PREPARED, "Changed preparation")
    _, inputs, routes = b.prepared(root)
    take = routes["gap"][0]
    meta = b.reference()
    path, rec = b.source(meta, seed)
    for name in ("best.pt", "config.json", "dev.npz"):
        check(digest(path/name) == rec["sha256"][name], "Source changed")
    gpu = card()
    check(b.audit.joint.CARDS[gpu["uuid"]] == gpu["physical_index"] in (3,4), "Unexpected GPU")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    device = dt.select_device()
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "Need one explicit GPU")
    env = dt.tr.env_info(device,dt.tr.MODEL_DIR)
    match(env, visible_devices_env=gpu["uuid"])
    check(b.rank.report._environment(env) == meta["protocol"]["environment"], "Environment changed")
    files = b.audit.dr.sources(None)
    for name in ("transfer_train.py", "short_joint.py"):
        files[str((b.HERE/name).relative_to(REPO))] = digest(b.HERE/name)
    precision = dict(dt.tr.precision_info(device,"P0"), deterministic=torch.are_deterministic_algorithms_enabled(),
                     cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"], readout="float32")
    match(read(path/"config.json"), precision=precision, source_sha256=files,
          model_sha256=dt.tr.model_hashes(dt.tr.MODEL_DIR))
    _, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = dt.reload_model(b.short_joint.ShortJoint(lm,"T1C").to(device), path/"best.pt").requires_grad_(False)
    samples, z = measure(net, device, inputs, take)
    del net, lm
    with np.load(path/"dev.npz", allow_pickle=False) as f:
        check(np.array_equal(inputs["ids"], f["ids"]), "Changed order")
        result = assess(z, f["logits"], f["gold"], inputs, take)
    result.update(run_id=run_id, source_run=source_run, seed=seed, split="dev", post_hoc=True,
                  warmups=1, repeats=4, samples=samples, card=gpu, environment=env, precision=precision,
                  mask_sha256=b.hash_indices(np.flatnonzero(take)), prepared_sha256=PREPARED,
                  script_sha256=digest(Path(__file__)), reference_sha256=b.REF_HASH)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder/"logits.npz", **z, gap_mask=take, ids=inputs["ids"])
    with (folder/"report.md").open("x", encoding="utf8") as f:
        f.write(render(result))
    result["output_sha256"] = {file:digest(folder/file) for file in ("logits.npz","report.md")}
    b.rank.write(folder/"summary.json",result)
    print(folder/"report.md", result["diff"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-run", default="uroute01")
    parser.add_argument("--seed", choices=[42], type=int, default=42)
    run(**vars(parser.parse_args()))
