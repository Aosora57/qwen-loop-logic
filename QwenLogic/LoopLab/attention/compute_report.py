"""Read-only U1 audit for seed 42. Reconstruct the cost ledger and print Markdown."""
import argparse
import io
import math
import os
from pathlib import Path
import random
import re
import sys

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_report as old
import rank_audit as ranks
from decision_errors import verified
from frozen_report import require_timing
from verify_decision import ROOT, REPO, HERE, INDEX, match, check, digest, read, strategy

STEPS = dict(U1A=801, U1B=1831, U1C=801, U1D=801, U1E=801, U1Cx=1424, U1Dx=1602, U3S=801)
MAIN = {k: 1 if k in ("U1A", "U1B") else 2 if k == "U3S" else 3 for k in STEPS}
POLICIES = dict(U1B="fixed K1", U1C="fixed K3", U1Cx="fixed K3", U1D="balanced K1,K3 pairs",
                U1Dx="balanced K1,K3 pairs", U3S="independent K1,K2; mean loss")
CUTS = {1831:[610,1221,1831], 801:[267,534,801], 1424:[475,949,1424], 1602:[534,1068,1602]}


def batches():
    from transformers import AutoTokenizer
    sys.path.insert(0, str(REPO/"QwenLogic"))
    import corpus
    import extract
    tok = AutoTokenizer.from_pretrained(REPO/"QwenLogic/model", local_files_only=True)
    lengths = sorted(len(x) for x, _ in extract.prepare(corpus.load()[0], tok))
    grouped = []
    for size in lengths:
        if not grouped or (len(grouped[-1])+1)*size > 9500:
            grouped.append([])
        grouped[-1].append(size)
    check(len(lengths) == 12126 and sum(lengths) == 2492412 and len(grouped) == 267
          and sum(len(g)*g[-1] for g in grouped) == 2499425, "Changed train shapes")
    return grouped


def spec(arm):
    k = MAIN[arm]
    single = k == 1
    joint = [] if arm in ("U1D","U1Dx") else [1,2] if arm == "U3S" else [k]
    return dict(strategy("B0" if single else "E0"), joint_budgets=joint, budgets=list(range(1,k+1)),
                selection_budget=k, window=None if single else old.joint.WINDOW)


def recipe(arm, base, seed=42):
    n = STEPS[arm]
    passes, tail = divmod(n, 267)
    return dict(base, epochs=passes+bool(tail), full_passes=passes, tail_batches=tail, schedule_steps=n,
                selection_steps=CUTS[n], microbatch_token_budget=2350, budget_sampling=POLICIES[arm],
                budget_seed=2026+seed if arm in ("U1D","U1Dx") else None)


def expected(arm, grouped, seed=42):
    """Generate independent data and budget sampling streams and recompute every microbatch."""
    data_rng, rng = random.Random(seed), random.Random(2026+seed)
    total = STEPS[arm]
    order = []
    while len(order) < total:
        indices = list(range(len(grouped)))
        data_rng.shuffle(indices)
        order.extend(indices)
    ks = []
    if arm in ("U1D", "U1Dx"):
        while len(ks) < total:
            first = rng.choice([1,3])
            ks.extend(([first], [4-first]))
    else:
        ks = [dict(U1A=[1], U1E=[1,3]).get(arm, spec(arm)["joint_budgets"])]*total
    warm = int(.06*total)
    for i, b in enumerate(order[:total]):
        lengths = grouped[b]
        n, w = len(lengths), lengths[-1]
        limit = [0,7600,5400,4200,3500][rng.randint(1,4)] if arm == "U1A" else 2350
        size = max(1, limit//w)
        parts = [lengths[j:j+size] for j in range(0, n, size)]
        micro = [dict(n=len(p), valid_tokens=sum(p), padded_tokens=len(p)*w) for p in parts]
        factor = ((i+1)/warm if i < warm else .1+.45*(1+math.cos(math.pi*(i-warm)/(total-warm))))
        depth = sum(28+4*(k-1) for k in ks[i])
        layer = n*w*depth
        dense = layer*(1024*(2048+1024+1024)+2048*1024+3*1024*3072)
        attn = depth*n*(w*(w+1)//2)*2*2048
        yield dict(step=i+1, data_pass=i//len(grouped)+1, batch=b, budgets=ks[i], lr=1e-5*factor,
                   n=n, width=w, microbatches=micro, valid_tokens=sum(lengths), padded_tokens=w*n,
                   padding_tokens=w*n-sum(lengths), forward_examples=n*len(ks[i]), forward_tokens=w*n*len(ks[i]),
                   forward_valid_tokens=sum(lengths)*len(ks[i]), layer_tokens=layer,
                   valid_layer_tokens=sum(lengths)*depth, projection_macs=dense,
                   attention_macs=attn, forward_flops=2*(dense+attn))


def aggregate(steps):
    fields = ("n","valid_tokens","padded_tokens","padding_tokens","forward_examples","forward_tokens",
              "forward_valid_tokens","layer_tokens","valid_layer_tokens","projection_macs","attention_macs","forward_flops")
    out = {k:sum(s[k] for s in steps) for k in fields}
    out.update(microbatch_count=sum(len(s["microbatches"]) for s in steps),
               budget_hist=np.bincount([k for s in steps for k in s["budgets"]], minlength=5).tolist())
    if "loss" in steps[0]:
        grads = [s["grad_norm"] for s in steps]
        out.update(loss=sum(s["n"]*s["loss"] for s in steps)/out["n"],
                   grad_mean=sum(grads)/len(grads), grad_max=max(grads))
    return out


def audit_steps(arm, t, grouped, seed=42):
    n = STEPS[arm]
    match(t, updates=n, selection_k=MAIN[arm], train_tokens=2492412, micro_scale=1.,
          new_param_grads={}, new_param_delta={})
    check(len(t["steps"]) == n and len(t["history"]) == 3, "Missing training records")
    for item, want in zip(t["steps"], expected(arm, grouped, seed), strict=True):
        match(item, **want)
        check(0 < item["loss"] < np.inf and 0 <= item["grad_norm"] < np.inf, "Invalid step loss or gradient")
    match(t, **aggregate(t["steps"]))
    start, best = 0, (-1, -np.inf)
    for stage, (row, stop) in enumerate(zip(t["history"], CUTS[n], strict=True), 1):
        d = row["dev"]
        score = d["correct"], -d["nll"]
        match(row, epoch=stage, start_step=start+1, end_step=stop, selected=score > best,
              **aggregate(t["steps"][start:stop]))
        check(0 < row["seconds"] < np.inf and 0 < row["peak"] < np.inf, "Missing stage cost")
        if score > best:
            best, chosen = score, stage
        start = stop
    match(t, chosen=chosen, chosen_step=CUTS[n][chosen-1], total_seconds=round(sum(x["seconds"] for x in t["history"]),4),
          peak_gib=max(x["peak"] for x in t["history"]))


def load(run, arm, rows, shared, ref, grouped, seed=42):
    path = ROOT/run/arm/f"s{seed}"
    cfg, t, ev = [read(path/f) for f in ("config.json","train.json","eval_dev.json")]
    hashes = {f:digest(path/f) for f in ("config.json","train.json","dev.npz","best.pt","candidates.npz")}
    rep = shared["protocol"]
    files = ref["source_sha256"].copy()
    for name in ("transfer_train.py","short_joint.py","preservation_timing.py","compute_train.py"):
        files[str((HERE/name).relative_to(REPO))] = digest(HERE/name)
    policy = spec(arm)
    budgets = policy["budgets"]
    for obj in (cfg,t,ev):
        match(obj, arm=arm, seed=seed, run_id=run, params=596049920, new_params=0, deterministic=True, head="letter")
    for obj in (cfg,t):
        match(obj, gate_path="P0", base_params=596049920, smoke=False, short=False)
    for obj in (cfg,ev):
        match(obj, budgets=budgets, tree=None, source_sha256=files, model_sha256=shared["validation"]["model"],
              precision=rep["precision"])
        env = obj["environment"]
        check(ranks.report._environment(env) == rep["environment"], "Runtime mismatch")
        uuid = old.joint.card(env)
        check(uuid in (old.joint.GPU3, old.joint.GPU4), "Unregistered card")
        match(env["physical_card"], uuid=uuid, physical_index=old.joint.CARDS[uuid])
    for obj in (t,ev):
        match(obj, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"],
              candidates_sha256=hashes["candidates.npz"])
    match(cfg, **policy, arm_spec=policy, hyperparameters=recipe(arm,ref["hyperparameters"],seed), mode="causal",
          tied_embeddings=True, trainable_tensors=310, new_param_names=[], projection_width=None)
    match(cfg["data"], train=12126, dev=1562, train_tokens=2492412, manifest=shared["validation"]["manifest"])
    audit_steps(arm, t, grouped, seed)
    match(ev, split="dev", n=len(rows), device=t["device"], eval_index_sha256=digest(INDEX),
          exact_k1=True, exact_selected=True, k1_max_abs_diff=0., train_sha256=hashes["train.json"],
          dev_sha256=hashes["dev.npz"], validation=dict(finite=True, ids_match=True, gold_match=True, budget_order=budgets))
    times = ev["latency"]
    check(set(times) == set(map(str,budgets)), "Missing timing")
    for tm in times.values():
        require_timing(tm, len(rows))
    match(ev, peak_gib=max(v["peak_gib"] for v in times.values()))
    with np.load(io.BytesIO(verified(path/"dev.npz",hashes["dev.npz"])), allow_pickle=False) as f:
        ids, y, z = f["ids"], f["gold"], f["logits"]
    check(ids.shape == y.shape == (len(rows),) and y.dtype.kind in "iu" and z.dtype == np.float32, "Dev arrays")
    ranks.report.validate_score_arrays(ids,y,z,rows,budgets)
    with np.load(io.BytesIO(verified(path/"candidates.npz",hashes["candidates.npz"])), allow_pickle=False) as f:
        candidates = f["logits"]
        check(np.array_equal(f["ids"],ids) and np.array_equal(f["gold"],y) and int(f["budget"]) == MAIN[arm]
              and np.array_equal(f["steps"],CUTS[STEPS[arm]]) and candidates.shape == (len(y),3,4)
              and candidates.dtype == np.float32 and np.array_equal(candidates[:,t["chosen"]-1], z[:,-1]),
              "Candidate alignment mismatch")
    for j, row in enumerate(t["history"]):
        d = row["dev"]
        s = ranks.rank_scores(candidates[:,j], y)
        hit = s["rank"] == 1
        match(d,n=len(y),correct=int(hit.sum()))
        check(abs(d["pct"]-100*hit.mean()) < .000101 and
              all(abs(d[k]-s[k].mean()) <= 2.1e-6 for k in ("nll","brier")), "Candidate score mismatch")
    rec = dict(train_seconds=t["total_seconds"], train_peak_gib=t["peak_gib"], latency=times,
               eval_card=ev["environment"]["physical_card"]["physical_index"],
               train_card=cfg["environment"]["physical_card"]["physical_index"],
               chosen=t["chosen"], history=t["history"], costs=aggregate(t["steps"]))
    return {k:ranks.stack([ranks.rank_scores(z[:,j],y)]) for j,k in enumerate(budgets)}, rec


def contrasts(arms):
    for left, right in (("U1E","U1A"), ("U1E","U1B"), ("U1E","U1C"), ("U1E","U1D"),
                        ("U1E","U1Cx"), ("U1E","U1Dx"), ("U1C","U1D"), ("U1Cx","U1C"),
                        ("U1Dx","U1D"), ("U1Cx","U1B"), ("U1Dx","U1B"), ("U1Cx","U1Dx"),
                        ("U3S","U1E")):
        if left in arms and right in arms:
            yield left, MAIN[left], right, MAIN[right]
    for a in arms:
        if a not in ("U1A","U1E"):
            yield a, MAIN[a], "U1A", 1
        if MAIN[a] > 1:
            yield a, MAIN[a], a, 1
        if a == "U3S":
            yield a, 2, "U1E", 2


def render(run, scores, resources, groups):
    lines = [f"# U1 步数、数据暴露与算量 · {run}", "",
             f"种子 42，开发集 {len(groups)} 题、{len(set(groups))} 个题干。每组 596,049,920 参数。"
             "U1A 复用 decision01/B0，U1E 复用 t101/T1C。U1B 延长单遍，U1C 与 U1Cx 固定 K3，"
             "U1D 与 U1Dx 每两个更新随机排序 K1 和 K3，末尾单步独立抽取。U3S 若列出则联合 K1 与 K2。",
             "", "U1A 与 U1E 及 801 步组的原始样本暴露相同。U1B、U1Cx、U1Dx 以 U1E 的层调用数近似匹配，"
             "实际含填充层 token 随批次变化。U1A 沿用历史微批上限 7600/5400/4200/3500 随机分区，"
             "仅执行 K1。其余每微批上限 2,350 token。三次候选按主预算正确数、较低 NLL、较早步骤选择。",
             "", "|组别|预算|主预算|正确数|准确率 %|Top2 %|平均名次|NLL|Brier|最大概率|ECE10|评测卡|毫秒/题|峰值 GiB|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, budgets in scores.items():
        rec = resources[name]
        for k, s in budgets.items():
            m, tm = ranks.metrics(s), rec["latency"][str(k)]
            lines.append(f"|{name}|K{k}|{'是' if k == MAIN[name] else ''}|{int((s['rank']==1).sum())}|"
                         f"{100*m['top1']:.4f}|{100*m['top2']:.4f}|{m['mean_rank']:.5f}|{m['nll']:.6f}|"
                         f"{m['brier']:.6f}|{m['confidence']:.6f}|{m['ece10']:.6f}|{rec['eval_card']}|"
                         f"{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|")
    lines += ["", "ECE10 按十个等宽置信度箱汇总。使用同批次前向测时，跨卡或不同负载下的差异仅供参考。"
              "配对区间按题干重采样 10,000 次，随机种子 62194。区间不覆盖训练随机性，未校正多重比较，"
              "本次单种子开发集分析仅供探索。",
              "", "|方案 − 对照|均差 pp|95% 区间|改对|改错|净增|换答|名次升/降|ΔNLL|ΔBrier|",
              "|---|---:|---|---:|---:|---:|---:|---|---:|---:|"]
    for a, i, b, j in contrasts(scores):
        d = old.base.paired(scores[b][j], scores[a][i], groups)
        lines.append(f"|{a}@{i} − {b}@{j}|{d['delta_pp']:+.4f}|{d['ci95']}|{d['fixed']}|{d['spoiled']}|"
                     f"{d['net']:+d}|{d['changed']}|{d['rank_better']}/{d['rank_worse']}|{d['delta_nll']:+.6f}|"
                     f"{d['delta_brier']:+.6f}|")
    lines += ["", "## 等进度选轮与实际成本", "",
              "末次候选为固定终点敏感性分析。样本按每次原批计一次，前向按实际预算分别累计。",
              "", "|组别|候选步|各次正确数|选中步|末次 NLL|末次 Brier|原样本|前向样本|微批数|K1/K2/K3 更新次数|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm, rec in resources.items():
        end = CUTS[STEPS[arm]]
        h = [r["dev"] for r in rec["history"]]
        c = rec["costs"]
        lines.append(f"|{arm}|{end}|{[d['correct'] for d in h]}|{end[rec['chosen']-1]}|{h[-1]['nll']:.6f}|"
                     f"{h[-1]['brier']:.6f}|{c['n']}|{c['forward_examples']}|{c['microbatch_count']}|{c['budget_hist'][1:4]}|")
    lines += ["", "|组别|原有效 token|原填充量|前向有效 token|前向含填充 token|有效层 token|含填充层 token|相对 E|训练卡|更新秒|峰值 GiB|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    reference = resources["U1E"]["costs"]
    for arm, rec in resources.items():
        c = rec["costs"]
        lines.append(f"|{arm}|{c['valid_tokens']}|{c['padding_tokens']}|{c['forward_valid_tokens']}|"
                     f"{c['forward_tokens']}|{c['valid_layer_tokens']}|{c['layer_tokens']}|"
                     f"{c['layer_tokens']/reference['layer_tokens']:.6f}|{rec['train_card']}|"
                     f"{rec['train_seconds']:.3f}|{rec['train_peak_gib']:.3f}|")
    lines += ["", "矩阵乘估算按实际含填充批形计算。每层每 token 包含 Q/K/V/O 与三次 FFN 投影，"
              "注意力 QK 与 AV 各计因果下三角。一次乘加按两次浮点操作，全参前反向近似前向的三倍。"
              "不计读出、归一化、非线性、优化器、验证和硬件分块开销。PFLOP 表示 10¹⁵ 次浮点操作。",
              "", "|组别|投影前向 PFLOP|注意力前向 PFLOP|合计前向 PFLOP|估计前反向 PFLOP|相对 E|",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, rec in resources.items():
        c = rec["costs"]
        lines.append(f"|{arm}|{2e-15*c['projection_macs']:.6f}|{2e-15*c['attention_macs']:.6f}|"
                     f"{c['forward_flops']*1e-15:.6f}|{c['forward_flops']*3e-15:.6f}|"
                     f"{c['forward_flops']/reference['forward_flops']:.6f}|")
    return "\n".join(lines)


def build(run, arms):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",run) and len(set(arms)) == len(arms)
          and set(arms) <= POLICIES.keys(), "Bad run ID or arms")
    rows, old_scores, refs, shared = old.load("u001",[42])
    groups = np.array([r["stem_group"] for r in rows])
    check(len(set(groups)) == 1546, "Unexpected stem count")
    grouped = batches()
    scores = dict(U1A={1:old_scores["B0"]}, U1E={k:old_scores[f"K{k}"] for k in (1,2,3)})
    rec = dict(U1A=refs["B0"][0], U1E=refs["T1C"][0])
    for arm in rec:
        c = aggregate(list(expected(arm,grouped)))
        match(rec[arm],layer_tokens=c["layer_tokens"])
        rec[arm]["costs"] = c
    for arm in arms:
        scores[arm], rec[arm] = load(run,arm,rows,shared,rec["U1A"],grouped)
    return render(run,scores,rec,groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="u101")
    p.add_argument("--seed", type=int, choices=[42], default=42)
    p.add_argument("--arms", nargs="+", choices=sorted(POLICIES), default=["U1B","U1C","U1D"])
    args = p.parse_args()
    print(build(args.run_id,args.arms))
