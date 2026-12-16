"""V3 paired dev audit. Reuse the locked A/C cells and verify new training ledgers."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_report as cost
from compute_report import old, ranks
from verify_decision import ROOT, HERE, REPO, INDEX, check, digest, intervals, match, read

LENGTH = dict(V3B=8, V3D=8, V3D1=8, V3D2=8, V3D4=8, V3E4=4, V3E16=16)
FROZEN = {"V3D1", "V3D2"}
CUTS = [267, 534, 801]


def parameters(arm):
    return 0 if arm in FROZEN else 1024 * (1 if arm == "V3D4" else LENGTH[arm])


def expected_steps(arm, groups, seed):
    """Match underlying batches and microbatch membership before adding positions."""
    single = arm == "V3B"
    extra = LENGTH[arm]
    for ref in cost.expected("U1A" if single else "U1E", groups, seed):
        n, w = ref["n"], ref["width"]
        depth = 28 if single else 64
        full = w + extra
        for item in ref["microbatches"]:
            for key in ("valid_tokens", "padded_tokens"):
                item[key] += extra * item["n"]
        valid = ref["valid_tokens"] + n * extra
        padded = n * full
        layer = padded * depth
        proj = layer * 1024 * (2*2048 + 2*1024 + 3*3072)
        attn = depth*n*full*(full+1)*2048
        yield dict(ref, original_width=w, width=full, valid_tokens=valid, padded_tokens=padded,
                   forward_tokens=padded*len(ref["budgets"]), forward_valid_tokens=valid*len(ref["budgets"]),
                   valid_layer_tokens=valid*depth, layer_tokens=layer, projection_macs=proj, attention_macs=attn,
                   forward_flops=2*(proj+attn))


def ledger(t, arm, groups, seed):
    match(t, updates=801, selection_k=1 if arm=="V3B" else 3, smoke=False, short=False)
    match(t["master"], dtype="float32", verified=True)
    learned = arm not in FROZEN
    check((t["master"]["token_index"] is not None) == learned, "Optimizer membership")
    for s, ref in zip(t["steps"], expected_steps(arm, groups, seed), strict=True):
        lr = ref.pop("lr")
        match(s, **ref)
        check(math.isclose(s["lr"], lr, rel_tol=1e-8) and math.isfinite(s["loss"]), "Invalid loss or LR")
    totals = cost.aggregate(t["steps"])
    match(t, layer_tokens=totals["layer_tokens"])
    history = t["history"]
    check([x["end_step"] for x in history] == CUTS, "Incorrect selection schedule")
    best = max(range(3), key=lambda i:(history[i]["dev"]["correct"], -history[i]["dev"]["nll"]))
    match(t, chosen=best+1, chosen_step=CUTS[best])
    if learned:
        g = np.asarray([s["token_grad"] for s in t["steps"]], dtype=float)
        u = np.asarray([s["token_update"] for s in t["steps"]], dtype=float)
        q = np.asarray([s["token_bf16_changed"] for s in t["steps"]], dtype=float)
        check(g.shape == u.shape == q.shape == (801, parameters(arm)//1024)
              and np.isfinite([g,u,q]).all() and (g>=0).all() and (q>=0).all() and (q<=1).all(), "Token trace")
        totals.update(grad=g.mean(0).tolist(), grad_max_per_row=g.max(0).tolist(),
                      moved=(u>0).sum(0).tolist(), bf16_steps=(q>0).sum(0).tolist())
    return totals


def load_cell(run, arm, seed, rows, shared, groups, baseline):
    folder = ROOT/run/arm/f"s{seed}"
    check(folder.resolve()==folder, "Unsafe path")
    cfg, t, ev = (read(folder/f) for f in ("config.json","train.json","eval_dev.json"))
    budgets = [1] if arm == "V3B" else [1,2,3]
    files = {f:digest(folder/f) for f in ("config.json","train.json","eval_dev.json","best.pt","dev.npz",
                                         "candidates.npz","initial.npz")}
    for doc in (cfg,t,ev):
        match(doc, run_id=run, seed=seed, arm=arm, params=596049920+parameters(arm),
              new_params=parameters(arm), deterministic=True, head="letter")
    match(cfg, smoke=False, short=False, tied_embeddings=True, selection_budget=budgets[-1],
          single=arm=="V3B", joint_budgets=[] if arm=="V3B" else [1,3])
    match(cfg["data"], train=12126,dev=1562,manifest=shared["validation"]["manifest"])
    if arm != "V3B":
        match(cfg, window=dict(start=6,end=9,width=4,method="euler"))
    href = baseline["hyperparameters"]
    keys = "epochs lr weight_decay warmup_frac grad_clip optimizer schedule dtype loss micro_scale microbatch_token_budget optimizer_fused budget_sampling"
    match(cfg["hyperparameters"], **{k:href[k] for k in keys.split()}, schedule_steps=801, selection_steps=CUTS)
    for doc in (cfg,ev):
        match(doc, budgets=budgets, model_sha256=shared["validation"]["model"],
              source_sha256=cfg["source_sha256"], precision=shared["protocol"]["precision"])
        env = doc["environment"]
        check(ranks.report._environment(env)==shared["protocol"]["environment"], "Runtime changed")
        gpu = old.joint.card(env)
        check(gpu in (old.joint.GPU3,old.joint.GPU4), "Unexpected physical card")
        match(env["physical_card"], uuid=gpu, physical_index=old.joint.CARDS[gpu])
    for name in ("latent_token_model.py","latent_token_train.py"):
        check(str((HERE/name).relative_to(REPO)) in cfg["source_sha256"], "Missing source")
    for name,h in cfg["source_sha256"].items():
        check(digest(REPO/name)==h, f"Changed executed source {name}")
    for doc in (t, ev):
        match(doc, config_sha256=files["config.json"], checkpoint_sha256=files["best.pt"],
              candidates_sha256=files["candidates.npz"])
    match(ev, split="dev", n=len(rows), exact_selected=True, eval_index_sha256=digest(INDEX),
          train_sha256=files["train.json"], dev_sha256=files["dev.npz"], initial_sha256=files["initial.npz"])
    totals = ledger(t,arm,groups,seed)
    with np.load(folder/"dev.npz",allow_pickle=False) as inp:
        ids,y,z = inp["ids"],inp["gold"],inp["logits"]
        ranks.report.validate_score_arrays(ids,y,z,rows,budgets)
    with np.load(folder/"candidates.npz",allow_pickle=False) as c:
        candidates = c["logits"]
        check(candidates.shape==(len(y),3,4) and np.array_equal(c["gold"],y) and np.array_equal(c["ids"],ids)
              and np.array_equal(c["steps"],CUTS) and int(c["budget"])==budgets[-1]
              and np.array_equal(candidates[:,t["chosen"]-1],z[:,-1]), "Candidate mismatch")
    for i, record in enumerate(t["history"]):
        values = ranks.rank_scores(candidates[:,i],y)
        match(record["dev"],correct=int((values["rank"]==1).sum()))
        check(all(abs(record["dev"][key]-values[key].mean())<3e-6 for key in ("nll","brier")), "Scoring drift")
    with np.load(folder/"initial.npz",allow_pickle=False) as init:
        check(np.array_equal(ids,init["ids"]) and np.array_equal(y,init["gold"])
              and int(init["budget"]) == budgets[-1], "Init order")
        iz = init["logits"]
    match(ev["initial_effect"], repeat_max_abs_diff=0.,
          changed_answers=int((iz.argmax(1)!=z[:,-1].argmax(1)).sum()))
    if arm in FROZEN:
        check(np.array_equal(iz,z[:,-1]),"Frozen input changed")
    for k in budgets:
        cost.require_timing(ev["latency"][str(k)],len(rows))
    meta = dict(arm=arm,run_id=run,seed=seed,new_params=parameters(arm),sha256=files,
                init=cfg["initialization"],tokens=ev["tokens"],effect=ev["initial_effect"],
                train_card=cfg["environment"]["physical_card"]["physical_index"],
                eval_card=ev["environment"]["physical_card"]["physical_index"],
                train_seconds=t["total_seconds"],train_peak_gib=t["peak_gib"],latency=ev["latency"],
                history=t["history"],chosen=t["chosen"],costs=totals,lr_max=max(s["lr"] for s in t["steps"]))
    result = {f"{arm[2:]}@{k}":ranks.rank_scores(z[:,j],y) for j,k in enumerate(budgets)}
    result[arm[2:]+"init"] = ranks.rank_scores(iz,y)
    return result,meta


def signed(diff, groups):
    diff = np.asarray(diff, dtype=np.int64)
    check(diff.ndim==2 and diff.shape[1]==len(groups), "Unpaired difference")
    return dict(net=int(diff.sum()),each=diff.sum(1).tolist(),pp=100*float(diff.mean()),
                ci95=intervals(diff,groups)[0])


def compare(data, groups):
    """One bootstrap unit per stem, preserving all budgets and seeds inside it."""
    hits = {k:v["rank"] == 1 for k,v in data.items()}
    metrics = {k:dict(ranks.metrics(v),correct=int(hits[k].sum()),each=hits[k].sum(1).tolist())
               for k,v in data.items()}
    pairs, transfer = {}, {}
    def pair(a,b):
        if a in hits and b in hits:
            pairs[a+"−"+b] = dict(old.base.paired(data[b],data[a],groups),
                                   each=(hits[a].astype(int)-hits[b]).sum(1).tolist())

    pair("B@1","A@1")
    pair("B@1","Binit")
    reference = hits["A@1"]
    for arm in dict.fromkeys(k.split("@")[0] for k in data if k.endswith("@3")):
        a,b,c = [f"{arm}@{k}" for k in (1,2,3)]
        for x in (a,b,c):
            pair(x,"A@1")
            if arm!="C":
                pair(x,"C"+x[-2:])
        pair(c,b)
        pair(c,a)
        pair(b,a)
        pair(c,arm+"init")
        if arm=="D":
            pair(c,"B@1")
            pair(a,"B@1")
        if arm.startswith("D") and arm!="D":
            for k in (1,2,3):
                pair(f"D@{k}",f"{arm}@{k}")
        if arm.startswith("E"):
            for k in (1,2,3):
                pair(f"{arm}@{k}",f"D@{k}")
        low,mid,deep = hits[a],hits[b],hits[c]
        triple = old.base.combination(reference,low,deep)
        wrong = ~(low | mid | deep)
        item = old.base.decompose(triple)
        item.update(all_wrong=int(wrong.sum()),all_wrong_each=wrong.sum(1).tolist(),
                    also_wrong_b0=int((wrong&~reference).sum()))
        if arm!="C":
            old_wrong = ~(hits["C@1"] | hits["C@2"] | hits["C@3"])
            item.update(escaped=int((old_wrong&~wrong).sum()),newly_all_wrong=int((wrong&~old_wrong).sum()),
                        all_wrong_reduction=signed(old_wrong.astype(int)-wrong,groups))
        transfer[arm] = item
    interaction = {}
    if "D@3" in hits and "B@1" in hits:
        single = hits["B@1"].astype(int)-reference
        for k in (1,2,3):
            loop = hits[f"D@{k}"].astype(int)-hits[f"C@{k}"]
            interaction[str(k)] = signed(loop-single,groups)
    if "D@3" in hits:
        # Hold fixed the trained weights within each loop arm, then compare K3-K1.
        interaction["depth"] = signed((hits["D@3"].astype(int)-hits["D@1"]) -
                                      (hits["C@3"].astype(int)-hits["C@1"]),groups)
    return dict(metrics=metrics, pairs=pairs, transfers=transfer, interaction=interaction)


def render(s):
    lines = [f"# V3 开发集分析 · {s['run_id']}", "",
             f"种子 {s['seeds']}。开发集 1,562 题，1,546 个题干组。A 是 B0，C 是 T1C，D 即 D3。"
             "每组按固定主预算选轮。init 表示保留本组训练后主干、恢复输入向量初值。"
             "Top1、Top2 和 ECE10 以百分数计，NLL 和 Brier 为每题均值。", "",
             "|组与预算|逐种子正确|Top1|Top2|NLL|Brier|ECE10|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name,m in s["metrics"].items():
        lines.append(f"|{name}|{m['each']}|{m['top1']*100:.4f}|{m['top2']*100:.4f}|{m['nll']:.6f}|"
                     f"{m['brier']:.6f}|{100*m['ece10']:.4f}|")
    lines += ["","## 配对比较","",
              "从右侧对照切换至左侧，按题干有放回重采样 10,000 次，随机数 62194。"
              "同题同种子所有参与比较的方案同步抽样。未校正开发集筛选和多重比较，不含全部训练随机性。",
              "","|比较|逐种子净增|差 pp|95% 区间|改对|改错|换答|ΔNLL|ΔBrier|",
              "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for name,p in s["pairs"].items():
        lines.append(f"|{name}|{p['each']}|{p['delta_pp']:+.4f}|{p['ci95']}|{p['fixed']}|{p['spoiled']}|"
                     f"{p['changed']}|{p['delta_nll']:+.6f}|{p['delta_brier']:+.6f}|")
    if s["interaction"]:
        lines += ["", "## 交互作用", "",
                  "主交互为 (D@3−C@3)−(B@1−A@1)。K1 和 K2 替换第一项的预算，"
                  "depth 比较 (D@3−D@1)−(C@3−C@1)。差异直接对四组逐题差重采样。",
                  "", "|预算|逐种子净变化|差 pp|95% 区间|","|---|---|---:|---|"]
        for name,p in s["interaction"].items():
            lines.append(f"|{name}|{p['each']}|{p['pp']:+.4f}|{p['ci95']}|")
    lines += ["","## 错误去向","",
              "三位码依次表示 A、该组 K1、该组 K3 是否答对。101 为恢复，001 为新增，110 为破坏，011 为浅层新增并保持。"
              "全错按同一模型 K1、K2、K3 都错计数，脱离和陷入均相对 C 的全错集合。该分析不使用标签选择预算。",
              "","|组|000|001|010|011|100|101|110|111|全错|其中 B0 也错|脱离|陷入|全错减少 pp 与区间|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name,t in s["transfers"].items():
        cells = "|".join(str(t["counts"][f"{i:03b}"]) for i in range(8))
        r = t.get("all_wrong_reduction")
        delta = f"{r['pp']:+.4f} {r['ci95']}" if r else "—"
        lines.append(f"|{name}|{cells}|{t['all_wrong']}|{t['also_wrong_b0']}|{t.get('escaped','—')}|"
                     f"{t.get('newly_all_wrong','—')}|{delta}|")
    lines += ["","## 成本与检查点","",
              "基座参数 596,049,920。原始批次和微批成员保持不变，计入扩展后的有效序列与填充。"
              "前反向 PFLOP 为投影、FFN 和因果三角注意力的估计值。批量摊销耗时来自各组重载测时，"
              "跨卡和跨时间的微小差异不宜解释为加速。选择和计时均不含后续干预。",
              "","|组|种子|新增参数|三个候选正确数|选轮|前向有效 token|填充后层 token|PFLOP|训练卡|更新秒|峰值 GiB|评测卡|各 K 毫秒/题|各 K 峰值 GiB|",
              "|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|---|---|"]
    for name, rows in s["resources"].items():
        for x in rows:
            c = x["costs"]
            times = [x["latency"][k] for k in sorted(x["latency"])]
            lines.append(f"|{name}|{x['seed']}|{x['new_params']}|{[j['dev']['correct'] for j in x['history']]}|"
                         f"{x['chosen']}|{c['forward_valid_tokens']}|{c['layer_tokens']}|{3e-15*c['forward_flops']:.4f}|"
                         f"{x['train_card']}|{x['train_seconds']:.2f}|{x['train_peak_gib']:.3f}|{x['eval_card']}|"
                         f"{[v['ms_per_sample'] for v in times]}|{[v['peak_gib'] for v in times]}|")
    lines += ["","## 嵌入更新与初始值干预","",
              "每行梯度为裁剪前 L2 在 801 步的均值。BF16 变化步数计算相邻更新后有元素不同的步数。"
              "位移、BF16 元素变化率和恢复初值后的主预算换答均使用选中的检查点。冻结对照不进入优化器。",
              "","|组|种子|行号|峰值 LR|平均梯度|BF16 变化步数|相对 L2 位移 %|BF16 元素变化 %|组内恢复初值换答|最大分数差|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in s["resources"].items():
        if name in ("A","C"):
            continue
        for x in rows:
            c, t, e = x["costs"], x["tokens"], x["effect"]
            for i,d in enumerate(t["relative_delta"]):
                train = f"{x['lr_max']:.3g}|{c['grad'][i]:.6g}|{c['bf16_steps'][i]}" if "grad" in c else "—|—|—"
                lines.append(f"|{name}|{x['seed']}|{i+1}|{train}|{100*d:.4f}|{100*t['bf16_changed'][i]:.3f}|"
                             f"{e['changed_answers'] if not i else '—'}|{e['max_abs_diff'] if not i else '—'}|")
    return "\n".join(lines)+"\n"


def init_checks(resources):
    for i,_ in enumerate(resources["A"]):
        paired = [resources[key][i]["init"]["sha256"] for key in ("B","D","D2") if key in resources]
        check(len(set(paired)) <= 1, "Initial embeddings differ across matched cells")


def build(run, tag, arms, seeds):
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",key) for key in (run,tag))
          and len(arms)==len(set(arms)) and seeds==sorted(set(seeds)) and set(seeds)<=set(range(42,47)),
          "Bad report arguments")
    folder = ROOT/run/"reports"/tag
    check(folder.resolve()==folder and not folder.exists(), "Unsafe or existing output")
    rows, archive, prior, shared = old.load("u001", seeds)
    groups = np.array([row["stem_group"] for row in rows])
    check(len(set(groups))==1546, "Stem alignment")
    batches = cost.batches()
    data = {"A@1":archive["B0"], **{f"C@{k}":archive[f"K{k}"] for k in (1,2,3)}}
    resources = {"A":prior["B0"],"C":prior["T1C"]}
    for key,arm in (("A","U1A"),("C","U1E")):
        for seed,record in zip(seeds,resources[key],strict=True):
            record["costs"] = cost.aggregate(list(cost.expected(arm,batches,seed)))
            match(record, layer_tokens=record["costs"]["layer_tokens"])
    for arm in arms:
        cells = [load_cell(run,arm,seed,rows,shared,batches,resources["A" if arm=="V3B" else "C"][i])
                 for i,seed in enumerate(seeds)]
        resources[arm[2:]] = [r for _,r in cells]
        data.update({k:ranks.stack([v[k] for v,_ in cells]) for k in cells[0][0]})
    init_checks(resources)
    result = dict(run_id=run, seeds=seeds, split="dev", resources=resources,
                  index_sha256=digest(INDEX), code_sha256=digest(Path(__file__)),
                  **compare(data,groups))
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        out = Path(tmp)/"report"
        out.mkdir()
        (out/"report.md").write_text(render(result), encoding="utf8")
        with (out/"predictions.csv").open("x",encoding="utf-8-sig",newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["id","stem_group","seed","gold", *data])
            for i,seed in enumerate(seeds):
                for j,r in enumerate(rows):
                    w.writerow([r["example_id"],groups[j],seed,r["answer"],*[s["pred"][i,j] for s in data.values()]])
        result["outputs"] = {name:digest(out/name) for name in ("report.md","predictions.csv")}
        ranks.write(out/"summary.json",result)
        out.rename(folder)
    print(folder/"report.md")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--arms", choices=sorted(LENGTH), nargs="+", default=["V3B","V3D"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = p.parse_args()
    build(args.run_id,args.tag,args.arms,args.seeds)
