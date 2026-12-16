"""CPU-only, read-only T4C/T4P dev audit. Print Markdown to stdout."""
import argparse
import io
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_errors import verified
from frozen_report import require_timing
from preserve_report import BASE, PADDED, events, sources
import rank_audit as rank
from specialize_report import reference
from first_pass_report import CARDS, HISTORICAL, cost_label, training_cards
from verify_decision import INDEX, ROOT, check, digest, match, read, strategy

ARMS = {"T4C": "second", "T4P": "first"}
EXTRA = 2*8*1024
VALID = 323547


def spec(arm):
    return dict(strategy("E0"), joint_budgets=[2], budgets=[1, 2], selection_budget=2, rank=8,
                residual_input=ARMS[arm], window=dict(start=6, end=9, calls=2))


def weights(path, source, meta):
    """Compare actual checkpoint tensors on CPU, without constructing a model."""
    load = dict(weights_only=True, map_location="cpu", mmap=True)
    current = torch.load(path, **load)
    base = torch.load(source, **load)
    check(set(current) == set(base) | {"A", "B"}, "Unexpected state keys")
    for k, value in base.items():
        check(value.dtype == current[k].dtype and torch.equal(value, current[k]), f"Frozen tensor changed: {k}")
    a, b = current["A"], current["B"]
    check(a.dtype == b.dtype == torch.float32 and a.shape == (8, 1024) and b.shape == (1024, 8),
          "Unexpected projection tensors")
    norm = float((b.double() @ a.double()).norm())
    check(0 < norm < np.inf and np.isclose(norm, meta["ba_frobenius"], rtol=1e-5, atol=0), "Invalid BA norm")
    check(float(b.abs().max()) == meta["new_param_delta"]["B"], "B did not start at zero or changed")


def check_metric(d, s):
    hit = s["rank"] == 1
    match(d, n=len(hit), correct=int(hit.sum()))
    check(abs(d["pct"]-100*hit.mean()) <= .000101 and
          all(abs(d[f]-s[f].mean()) <= 2.1e-6 for f in ("nll", "brier")), "Dev metric mismatch")


def verify_probe(z, original, gold, before, after):
    """Validate K1 and recompute K2 drift from independent saved logits."""
    check(z.shape == (len(gold), 2, 4) and z.dtype == np.float32 and np.isfinite(z).all(), "Dev scores")
    check(np.array_equal(z[:, 0], original), "K1 is not B0")
    check(not np.array_equal(z[:, 1], original), "K2 has no logit change")
    low, high = [rank.rank_scores(x, gold) for x in z.transpose(1, 0, 2)]
    match(before, k1_exact=True, k2_exact=True, valid_tokens=VALID, delta_rms=0., effective_rms=0.,
          relative_drift=0., changed_element_fraction=0., logit_max_abs=0., logit_rms=0., changed_answers=0,
          k2=before["k1"])
    diff = z[:, 1]-original
    match(after, k1_exact=True, k2_exact=False, valid_tokens=VALID, k1=before["k1"],
          first_rms=before["first_rms"], second_rms=before["second_rms"],
          changed_answers=int((low["pred"] != high["pred"]).sum()), logit_max_abs=float(np.abs(diff).max()))
    check(np.isclose(np.sqrt(np.mean(diff.astype(np.float64)**2)), after["logit_rms"], rtol=2e-6, atol=0),
          "K2 logit RMS mismatch")
    check(all(0 < after[k] < np.inf for k in ("first_rms", "second_rms", "effective_rms", "delta_rms",
              "relative_drift")) and 0 < after["changed_element_fraction"] <= 1, "Invalid hidden drift")
    check_metric(after["k1"], low)
    check_metric(after["k2"], high)
    return low, high


def training(t, sunk):
    tokens = 32*PADDED
    match(t, updates=267, selection_k=2, chosen=1, train_tokens=2492412, layer_tokens=tokens,
          micro_scale=1., eval_budgets=[1, 2], frozen_equal=True, reload_max_diff=0.,
          state_dict_keys_match=True, reloaded=t["after"])
    check(len(t["history"]) == 1 and t["device"] in ("cuda", "cuda:0") and
          0 < t["total_seconds"] < np.inf and 0 < t["peak_gib"] < np.inf, "Incomplete training")
    row = t["history"][0]
    match(row, epoch=1, selected=True, n=12126, seconds=t["total_seconds"], peak=t["peak_gib"],
          budget_hist=[0, 0, 267, 0, 0], layer_tokens=tokens, dev=t["after"]["k2"])
    check(0 < row["loss"] < np.inf, "Invalid training loss")
    gs = t["gradients"]
    check(len(gs) == 267 and gs[0]["A"] == 0 and gs[0]["B"] > 0 and
          all(0 <= g[k] < np.inf for g in gs for k in ("A", "B", "norm")), "Gradient history")
    maxima = {k: max(g[k] for g in gs) for k in ("A", "B")}
    check(t["new_param_grads"] == maxima and set(t["new_param_delta"]) == {"A", "B"}
          and all(0 < x < np.inf for x in (*maxima.values(), *t["new_param_delta"].values())), "Missing update")
    match(t["cost"], b0=sunk, increment=dict(seconds=t["total_seconds"], layer_tokens=tokens),
          training_total=dict(seconds=round(sunk["seconds"]+t["total_seconds"], 3),
                              layer_tokens=sunk["layer_tokens"]+tokens))


def load(run, arm, rows, base, original, shared):
    seed = base["seed"]
    folder = ROOT/run/arm/f"s{seed}"
    c, t, ev = [read(folder/name) for name in ("config.json", "train.json", "eval_dev.json")]
    hashes = {f: digest(folder/f) for f in ("config.json", "train.json", "dev.npz", "best.pt")}
    protocol, facts = shared["protocol"], shared["validation"]
    files = {**base["source_sha256"], **sources("residual_preserve.py", "frozen_sweep.py")}
    precision = dict(protocol["precision"], residual="float32", residual_add="float32")
    sunk = dict(seconds=base["train_seconds"], layer_tokens=base["layer_tokens"])
    init = dict(run_id=base["run_id"], arm="B0", seed=seed, chosen=base["chosen"],
                sha256=base["sha256"], cost=sunk)
    hp = dict(base["hyperparameters"], lr=1e-4, epochs=1, microbatch_token_budget=2350,
              budget_sampling="fixed K2", selection="fixed_epoch_1",
              initialization="A kaiming_uniform sqrt(5), B zero", residual_scale=1.)
    for obj in (c, t, ev):
        match(obj, run_id=run, seed=seed, arm=arm, head="letter", deterministic=True,
              params=BASE+EXTRA, new_params=EXTRA, initialization=init)
    for obj in (c, t):
        match(obj, short=False, smoke=False, gate_path="P0", base_params=BASE, trainable_params=EXTRA)
    for obj in (c, ev):
        match(obj, budgets=[1, 2], tree=None, precision=precision, model_sha256=facts["model"], source_sha256=files)
        check(rank.report._environment(obj["environment"]) == protocol["environment"], "Runtime mismatch")
    for obj in (t, ev):
        match(obj, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"])
    s = spec(arm)
    match(c, **s, arm_spec=s, mode="causal", tied_embeddings=True, new_param_names=["A", "B"],
          trainable_tensors=2, frozen_backbone=True, hyperparameters=hp)
    match(c["data"], train=12126, dev=len(rows), test=1594, train_tokens=2492412, manifest=facts["manifest"])
    training(t, sunk)
    weights(folder/"best.pt", ROOT/base["run_id"]/"B0"/f"s{seed}"/"best.pt", t)
    cards = training_cards(run, c, ev)
    match(ev, split="dev", n=len(rows), device=t["device"], train_sha256=hashes["train.json"],
          eval_index_sha256=digest(INDEX), dev_sha256=hashes["dev.npz"], after=t["after"], frozen_equal=True,
          validation=dict(finite=True, ids_match=True, gold_match=True, budget_order=[1, 2]))
    latency = ev["latency"]
    check(set(latency) == {"1", "2"}, "Missing timing")
    for item in latency.values():
        require_timing(item, len(rows))
    match(ev, peak_gib=max(x["peak_gib"] for x in latency.values()),
          seconds_total=sum(x["seconds"] for x in latency.values()))
    with np.load(io.BytesIO(verified(folder/"dev.npz", hashes["dev.npz"])), allow_pickle=False) as data:
        ids, y, z = data["ids"], data["gold"], data["logits"]
    check(ids.shape == y.shape == (len(rows),) and y.dtype.kind in "iu", "Dev arrays")
    rank.report.validate_score_arrays(ids, y, z, rows, [1, 2])
    low, high = verify_probe(z, original, y, t["before"], t["after"])
    return low, high, dict(**cards, after=t["after"], before=t["before"], cost=t["cost"], peak=t["peak_gib"],
                           latency=latency, norm=t["ba_frobenius"])


def render(run, source, seeds, groups, cells):
    scores = {key: rank.stack([items[key] for items, _ in cells]) for key in cells[0][0]}
    lines = [f"# T4 冻结主干与低秩修正 · {run}", "",
             f"开发集 {len(groups)} 题、{len(set(groups))} 个题干。种子依次为 {' / '.join(map(str,seeds))}。"
             f"逐张量核对 {source} 同种子 B0 主干与两个检查点，重载后的 K1 分数逐值等于 B0。"
             "初始化记录中 K1 和 K2 均等于 B0。两组都在零起始闭区间 [6,9] 完整运行两次，"
             "T4C 投影第二次增量，T4P 投影第一次增量。差值检验投影输入的作用。",
             "", f"冻结 {BASE:,} 参数，只训练秩 8 的 FP32 投影 A、B，共 {EXTRA:,} 新参数。"
             "仅监督 K2，峰值学习率 1e−4，固定一轮 267 步。ECE10 按最大概率分十个等宽箱，合并各种子题次。",
             "", "|模型@预算|逐种子正确数|准确率 %|Top2 %|平均名次|正解概率|最大概率|NLL|Brier|ECE10|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in scores.items():
        m = rank.metrics(s)
        counts = " / ".join(map(str, (s["rank"] == 1).sum(1)))
        lines.append(f"|{name}|{counts}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|{m['mean_rank']:.5f}|"
                     f"{m['gold_p']:.6f}|{m['confidence']:.6f}|{m['nll']:.6f}|{m['brier']:.6f}|{m['ece10']:.6f}|")
    lines += ["", "先按题平均种子差，再按题干配对重采样 10,000 次，随机种子 62194。"
              "区间未校正多重比较，不含全部训练随机性。相对 B0 的差也是相对本组 K1 的差。"
              "多轮使用同一开发集，结果仅供探索。",
              "", "|方案 − 对照|逐种子差 pp|均差 pp|95% 区间|改对|改错|净增|同答 %|Δ正解概率|ΔNLL|ΔBrier|",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a, b in (("T4C@2", "B0"), ("T4P@2", "B0"), ("T4C@2", "T4P@2")):
        d = rank.paired(scores[b], scores[a], groups)
        p = d["bootstrap"]
        each = " / ".join(f"{x:+.4f}" for x in p["each"])
        prob = float((scores[a]["gold_p"]-scores[b]["gold_p"]).mean())
        lines.append(f"|{a} − {b}|{each}|{p['pp']:+.4f}|{p['ci95']}|{d['fixed']}|{d['spoiled']}|"
                     f"{d['fixed']-d['spoiled']:+d}|{100-p['answer_change_rate']:.4f}|{prob:+.6f}|"
                     f"{d['delta_nll']:+.6f}|{d['delta_brier']:+.6f}|")
    lines += ["", "各位依次为独立 B0、本组 K1、本组 K2，1 代表正确，按题次合计。",
              "", "|方案|000|001|010|011|100|101|110|111|主预算净增|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        d = events(scores, arm)
        lines.append(f"|{arm}|"+"|".join(map(str, d["counts"].values()))+f"|{d['deep_minus_b0']:+d}|")
    lines += ["", "## 实际修正", "", "有效增量指 FP32 加法后转回 BF16 所保留的变化，统计覆盖全部有效 token。"
              "相对漂移使用有效增量范数除以首遍窗口输出范数。隐藏统计来自训练结束和独立重载的一致记录，"
              "分数变化从逐题 logits 重算。",
              "", "|组别|种子|BA 范数|首次增量 RMS|二次增量 RMS|投影 RMS|有效 RMS|改变元素 %|相对漂移|分差 RMS|最大绝对分差|换答|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, (_, rec) in zip(seeds, cells, strict=True):
        for arm in ARMS:
            r = rec[arm]
            h = r["after"]
            lines.append(f"|{arm}|{seed}|{r['norm']:.7g}|{h['first_rms']:.7g}|{h['second_rms']:.7g}|"
                         f"{h['delta_rms']:.7g}|{h['effective_rms']:.7g}|{100*h['changed_element_fraction']:.5f}|"
                         f"{h['relative_drift']:.7g}|{h['logit_rms']:.7g}|{h['logit_max_abs']:.7g}|{h['changed_answers']}|")
    base_card = CARDS[cells[0][1]["B0"]["eval_gpu"]]
    timing_note = (f"物理卡 {base_card} 评测按 36 批独立计时，" if run in HISTORICAL else
                   f"B0 评测来自物理卡 {base_card}，其余组逐行标卡。各组均按 36 批独立计时，跨卡延迟不作比较。")
    lines += ["", "## 成本", "", "秒数和含填充层 token 成对列出。全程为同种子 B0 加本组训练更新。"
              f"{timing_note}延迟单位为毫秒/题，显存为 PyTorch 分配峰值 GiB。"
              "K1、K2 开发集分别为 9,208,836 和 10,524,384 层 token。"
              "K2 另有低秩投影，每 token 16,384 次乘加。",
              "", "|模型|种子|新增训练|全程训练|新增训练峰值|全程峰值|K1 延迟|K2 延迟|K1 峰值|K2 峰值|",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for seed, (_, rec) in zip(seeds, cells, strict=True):
        base = rec["B0"]
        t = base["latency"]["1"]
        lines.append(f"|B0|{seed}|—|{base['train_seconds']:.3f} / {base['layer_tokens']}|—|"
                     f"{base['train_peak_gib']:.3f}|{t['ms_per_sample']:.4f}|—|{t['peak_gib']:.3f}|—|")
        for arm in ARMS:
            r = rec[arm]
            cost = "|".join(f"{r['cost'][k]['seconds']:.3f} / {r['cost'][k]['layer_tokens']}"
                            for k in ("increment", "training_total"))
            lo, hi = r["latency"]["1"], r["latency"]["2"]
            lines.append(f"|{cost_label(arm, r)}|{seed}|{cost}|{r['peak']:.3f}|{max(r['peak'],base['train_peak_gib']):.3f}|"
                         f"{lo['ms_per_sample']:.4f}|{hi['ms_per_sample']:.4f}|{lo['peak_gib']:.3f}|{hi['peak_gib']:.3f}|")
    return "\n".join(lines)


def build(run, source, seeds):
    check(run != source and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", k) for k in (run, source)), "Bad run ID")
    check(len(seeds) == len(set(seeds)) > 0 and all(0 <= s < 2**32 for s in seeds), "Invalid seeds")
    rows = rank.report.index_rows("dev")
    ids = [r["example_id"] for r in rows]
    y, groups = (np.array([r[k] for r in rows]) for k in ("answer", "stem_group"))
    check(len(ids) == len(set(ids)) == 1562 and len(set(groups)) == 1546, "Invalid dev index")
    cells, shared = [], {}
    for seed in seeds:
        base, _ = reference(ROOT/source, "B0", seed, ids, y, shared)
        match(base, layer_tokens=PADDED*28*3)
        match(base["hyperparameters"], micro_scale=1.)
        require_timing(base["latency"]["1"], len(rows))
        path = ROOT/source/"B0"/f"s{seed}"/"dev.npz"
        with np.load(io.BytesIO(verified(path, base["sha256"]["dev.npz"])), allow_pickle=False) as archive:
            original = archive["logits"][:, 0]
        scores, records = {"B0": rank.rank_scores(original, y)}, {"B0": base}
        for arm in ARMS:
            low, high, records[arm] = load(run, arm, rows, base, original, shared)
            scores[arm+"@1"], scores[arm+"@2"] = low, high
        check(records["T4C"]["before"] == records["T4P"]["before"], "Different initial probe")
        cells.append((scores, records))
    return render(run, source, seeds, groups, cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="t401")
    p.add_argument("--source-run", default="decision01")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = p.parse_args()
    torch.set_num_threads(2)
    print(build(args.run_id, args.source_run, args.seeds))
