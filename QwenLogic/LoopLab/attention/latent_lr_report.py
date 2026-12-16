"""Audit the single 5x probe after the frozen and native V3 controls."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from latent_token_report import ROOT, REPO, HERE, load_cell, read, digest, check, match, cost, old, ranks

SOURCE = "latent_token01"
PROBE = "latent_lr5_01"


def compare_steps(steps, first):
    check(len(steps)==801, "LR trace incomplete")
    for i,s in enumerate(steps,1):
        check(s["step"]==i and s["lr"]>0 and math.isclose(s["token_lr"],s["lr"]*5,rel_tol=1e-12),
              "Learning rate mismatch")
    start = steps[0]
    keys = ("batch","budgets","width","microbatches","lr","loss","grad_norm","token_grad","token_grad_clipped")
    check(all(start[k]==first[k] for k in keys),"Initial gradients or data differ")
    ratios = np.array(start["token_update"]) / np.array(first["token_update"])
    check(ratios.shape==(8,) and np.allclose(ratios,5,rtol=.01,atol=0), "Initial displacement")
    return ratios.tolist()


def run():
    out = ROOT/PROBE/"reports/dev42"
    check(not out.exists() and out.resolve()==out,"Existing or unsafe output")
    rows, ref, origin, shared = old.load("u001",[42])
    groups = np.array([r["stem_group"] for r in rows])
    batches = cost.batches()
    cells, inputs = {}, {}
    for label, source, arm in (("1×", SOURCE, "V3D"),("冻结",SOURCE,"V3D2"),("5×",PROBE,"V3D")):
        values,meta = load_cell(source,arm,42,rows,shared,batches,origin["T1C"][0])
        cells[label] = {name.replace(arm[2:],label,1):ranks.stack([s]) for name,s in values.items()}
        inputs[label] = meta
    one,five = inputs["1×"], inputs["5×"]
    check(one["init"]==five["init"]==inputs["冻结"]["init"],"Unpaired token initialization")
    folder = ROOT/PROBE/"V3D/s42"
    cfg = read(folder/"config.json")
    match(cfg["lr_reference"],run_id=SOURCE,config_sha256=one["sha256"]["config.json"],
          train_sha256=one["sha256"]["train.json"],initial_sha256=one["init"]["sha256"])
    match(cfg["hyperparameters"],token_lr=5e-5, token_lr_multiplier=5,token_optimizer_group=1)
    check(cfg["source_sha256"][str((HERE/"latent_lr_probe.py").relative_to(REPO))]==digest(HERE/"latent_lr_probe.py"),
          "Probe source changed")
    first = read(ROOT/SOURCE/"V3D/s42/train.json")["steps"][0]
    ratios = compare_steps(read(folder/"train.json")["steps"],first)
    data = {f"C@{k}":ref[f"K{k}"] for k in (1,2,3)}
    for v in cells.values():
        data.update(v)
    metrics = {k:ranks.metrics(v) for k,v in data.items()}
    lines = ["# V3-D 单独调整隐式向量学习率","",
             "探索性补充，种子 42。三组八行完全同初值。5× 组仅隐式参数峰值 LR 为 5e−5，主干仍为 1e−5。"
             "首步的原批、微批、原始和裁剪后梯度、损失完全相同，逐步复核 801 次实际学习率比。"
             f"首步各行位移比范围 {min(ratios):.4f}–{max(ratios):.4f}。init 表示在当前主干恢复初始向量。",
             "","|组|正确|Top1 %|Top2 %|NLL|Brier|ECE10 %|","|---|---:|---:|---:|---:|---:|---:|"]
    for k,m in metrics.items():
        lines.append(f"|{k}|{m['rank_counts'][0]}|{m['top1']*100:.4f}|{m['top2']*100:.4f}|"
                     f"{m['nll']:.6f}|{m['brier']:.6f}|{m['ece10']*100:.4f}|")
    pairs = {}
    lines += ["","|差值|改对|改错|净增|换答|差 pp|95% 区间|ΔNLL|ΔBrier|","|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for k in (1,2,3):
        a=f"5×@{k}"
        for b in [f"{s}@{k}" for s in ("C","1×","冻结")]+(["5×init","5×@1"] if k==3 else []):
            p=old.base.paired(data[b],data[a],groups)
            pairs[a+"−"+b]=p
            lines.append(f"|{a}−{b}|{p['fixed']}|{p['spoiled']}|{p['net']:+d}|{p['changed']}|{p['delta_pp']:+.4f}|"
                         f"{p['ci95']}|{p['delta_nll']:+.6f}|{p['delta_brier']:+.6f}|")
    lines += ["","|组|选轮|向量相对位移 %|BF16 元素变化 %|执行秒|训练峰值 GiB|K1/K2/K3 毫秒/题|各预算峰值 GiB|",
              "|---|---:|---|---|---:|---:|---|---|"]
    for name,x in inputs.items():
        a,b = (np.array(x["tokens"][k])*100 for k in ("relative_delta","bf16_changed"))
        tm=[x["latency"][str(k)] for k in (1,2,3)]
        lines.append(f"|{name}|{x['chosen']}|{a.min():.4f}–{a.max():.4f}|{b.min():.3f}–{b.max():.3f}|"
                     f"{x['train_seconds']:.2f}|{x['train_peak_gib']:.3f}|{[v['ms_per_sample'] for v in tm]}|"
                     f"{[v['peak_gib'] for v in tm]}|")
    lines += ["","同一开发集的事后探针，区间按题干抽样。模型参数量和计算量均与 1× 组相同，"
              "实际更新选择仍可能通过主干协同训练改变预测。"]
    out.mkdir(parents=True,exist_ok=False)
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    ranks.write(out/"summary.json",dict(steps=801,first_update_ratio=ratios,inputs=inputs,metrics=metrics,
                paired=pairs,script=digest(Path(__file__)),report=digest(out/"report.md")))
    print(out)


if __name__=="__main__":
    run()
