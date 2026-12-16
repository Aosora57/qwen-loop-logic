"""Read-only experiment inputs. Compare U4 branches to the archived T1C control."""
import argparse
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import branch_train as train
import rank_audit as rank
from rank_audit import ROOT, report, read, require, sha, write

rp = train.replay
expect = report._expect


def basis(shapes,split):
    count,rows,tokens = {"dev":(36,1562,328887),"train":(267,12126,2499425)}[split]
    require(len(shapes)==count and all(0<n*l<=9500 and n>0 for n,l in shapes)
            and sum(n for n,_ in shapes)==rows and sum(n*l for n,l in shapes)==tokens,"Wrong batch shapes")
    return rp.cost_basis(SimpleNamespace(**read(train.dt.tr.MODEL_DIR/"config.json")),shapes)


def dev_costs(arm,ks,b):
    costs = {}
    for k in ks:
        visits = {part:[k if 6<=i<=9 and (arm=="U4A" or part==train.BRANCH[arm]) else 1 for i in range(28)]
                  for part in ("attn","ffn")}
        costs[str(k)] = rp.costs(visits,b,323547)
    return costs


def epoch_cost(arm,costs,b):
    endpoint = train.training_cost(costs,b,2492412)
    if arm=="U4A":
        endpoint.update(full_layer_tokens=64*b["padded_tokens"],partial_layer_tokens=0)
    return endpoint


def load(run,arm,index,base,source_cfg,shapes):
    folder = ROOT/run/arm/"s42"
    c,t,ev = [read(folder/f) for f in ("config.json","train.json","eval_dev.json")]
    hashes = {f:sha(folder/f) for f in ("config.json","train.json","best.pt","eval_dev.json","dev.npz")}
    b = basis(c["dev_shapes"],"dev")
    spec = train.spec(arm,b)
    ks = spec["budgets"]
    expected = dev_costs(arm,ks,b)
    for key in ("train_shapes","dev_shapes"):
        require(c[key]==shapes.setdefault(key,c[key]),"Batch partition mismatch")
    source = dict(base["source_sha256"],**train.sources())
    common = dict(arm=arm,run_id=run,seed=42,params=596049920,new_params=0,deterministic=True,head="letter")
    for obj in (c,t,ev):
        expect(obj,**common)
    for obj in (c,t):
        expect(obj,base_params=596049920,gate_path="P0",smoke=False,short=False)
    for obj in (c,ev):
        expect(obj,budgets=ks,precision=source_cfg["precision"],tree=None,source_sha256=source,
               model_sha256=source_cfg["model_sha256"],dev_costs=expected)
        require(report._environment(obj["environment"])==report._environment(source_cfg["environment"]),
                "Mismatched runtime")
    for obj in (t,ev):
        expect(obj,config_sha256=hashes["config.json"],checkpoint_sha256=hashes["best.pt"])
    devices = rp.audit.short_cards(run,arm,42,c["environment"],ev["environment"])
    expect(c,**spec,arm_spec=spec,mode="causal",trainable_tensors=310,new_param_names=[],projection_width=None,
           tied_embeddings=True,hyperparameters=base["hyperparameters"],data=source_cfg["data"])
    each = epoch_cost(arm,expected,basis(c["train_shapes"],"train"))
    total = {k:3*v for k,v in each.items() if not k.endswith("_calls")}
    expect(t,selection_only_k3=True,updates=801,selection_k=3,train_tokens=2492412,micro_scale=1.,
           train_cost=total,new_param_grads={},new_param_delta={})
    require(t["device"] in ("cuda","cuda:0"),"Expected GPU")
    expect(ev,device=t["device"],exact_k1=True,k1_max_abs_diff=0.,exact_selected_k3=True,split="dev",n=len(index),
           eval_index_sha256=sha(report.INDEX),train_sha256=hashes["train.json"],dev_sha256=hashes["dev.npz"],
           validation=dict(ids_match=True,gold_match=True,budget_order=ks,finite=True))
    latency = ev["latency"]
    require(set(latency)==set(map(str,ks)),"Latency budget mismatch")
    for r in latency.values():
        require(r["seconds"]>0 and r["peak_gib"]>0 and r["batch_count"]==36 and
                abs(r["ms_per_sample"]-1000*r["seconds"]/len(index))<.0001,"Invalid latency")
    expect(ev,peak_gib=max(v["peak_gib"] for v in latency.values()),
           seconds_total=sum(v["seconds"] for v in latency.values()))
    with np.load(folder/"dev.npz",allow_pickle=False) as f:
        z,ids,y = f["logits"],f["ids"],f["gold"]
    report.validate_score_arrays(ids,y,z,index,ks)
    require(z.dtype==np.float32 and y.dtype.kind in "iu","Unexpected score dtype")
    scores = {k:rank.rank_scores(z[:,i],y) for i,k in enumerate(ks)}
    rp.audit.tr.dr.history(t,scores[3],spec,42)
    for row in t["history"]:
        expect(row,cost=each,layer_tokens=64*2499425,valid_tokens=2492412)
        rp.audit.tr.validate_aux("S4J",row)
    return scores,dict(**common,**devices,sha256=hashes,source_sha256=source,chosen=t["chosen"],
                       train_seconds=t["total_seconds"],train_peak_gib=t["peak_gib"],latency=latency,
                       epoch_cost=each,dev_costs=expected,train_cost=total,history=t["history"])


def analyze(scores,groups):
    metrics,paired = {},{}
    for arm,items in scores.items():
        for k,s in items.items():
            key = f"{arm}@K{k}"
            metrics[key] = dict(**rank.metrics(s),correct=int((s["rank"]==1).sum()))
            refs = [("U4A",k)] if arm!="U4A" and k<=3 else []
            if k!=1:
                refs.append((arm,1))
            if k!=3:
                refs.append((arm,3))
            if k>3 or (arm!="U4A" and k==2):
                refs.append(("U4A",3))
            for other,j in refs:
                paired[f"{key} − {other}@K{j}"] = rank.paired(rank.stack([scores[other][j]]),rank.stack([s]),groups)
    return metrics,paired


def render(summary):
    lines = [f"# U4 分支训练 · {summary['run_id']} · dev seed 42","",
             "U4A 复用 t101/T1C。U4B 的额外轮只执行注意力残差，U4C 只执行 FFN 残差。"
             "每轮仍按整块 1/K 阻尼。三组配方均独立运行 K1 和 K3，监督等权、零辅助损失，"
             "三轮 801 步，以 K3 正确数优先、NLL 较低次之、较早轮次最后选权重。只列实际执行组。","",
             "**主比较固定 K3 对 K3**。K2 为插值，K>3 是依真实开发集批形状选择的近似等算量外推，"
             "均未参与选轮。同调用轮次的分支计算量不同。单种子开发集结果只供探索。",
             "", "|组别|选中轮|答对|准确率%|Top2%|平均名次|NLL|Brier|置信度|ECE10|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for label,m in summary["metrics"].items():
        row = summary["resources"][label.split("@")[0]]
        lines.append(f"|{label}|{row['chosen']}|{m['correct']}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|"
                     f"{m['mean_rank']:.5f}|{m['nll']:.6f}|{m['brier']:.6f}|{m['confidence']:.6f}|{m['ece10']:.6f}|")
    lines += ["","按题干配对重采样 10,000 次，随机种子 62194。区间只反映题干抽样，未校正多次比较。"
              "K1 逐值核对同权重原单遍，K3 核对选中轮成绩。","",
              "|比较|Δpp|95%区间|改对|改错|换答|名次升/降|ΔNLL|ΔBrier|",
              "|---|---|---|---|---|---|---|---|---|"]
    for key,p in summary["paired"].items():
        b = p["bootstrap"]
        lines.append(f"|{key}|{b['pp']:+.4f}|{b['ci95']}|{p['fixed']}|{p['spoiled']}|{p['changed']}|"
                     f"{p['rank_better']}/{p['rank_worse']}|{p['delta_nll']:+.6f}|{p['delta_brier']:+.6f}|")
    lines += ["","## 训练与重载评测","",
              "训练累计按三轮 36,378 题次、有效和含填充 token 计。分支调用按每次 K1+K3 的注意力/FFN 次数。"
              "MAC 计 Q/K/V/O、因果 QK 和 AV、三 FFN 投影、末位四行读出，忽略逐元素运算。"
              "训练 FLOP 估计为前向 MAC × 6。训练秒仅含更新。跨物理卡计时不直接比较。","",
              "|组|训练卡|调用|完整/部分层token|有效注意力/FFN token|含填充注意力/FFN token|PFLOP|秒|峰值GiB|",
              "|---|---|---|---|---|---|---|---|---|"]
    for a,r in summary["resources"].items():
        c,e = r["train_cost"],r["epoch_cost"]
        lines.append(f"|{a}|{r['train_card']}|{e['attn_calls']}/{e['ffn_calls']}|"
                     f"{c['full_layer_tokens']}/{c['partial_layer_tokens']}|{c['valid_attn_tokens']}/{c['valid_ffn_tokens']}|"
                     f"{c['attn_tokens']}/{c['ffn_tokens']}|{c['approx_train_flops']/1e15:.5f}|"
                     f"{r['train_seconds']}|{r['train_peak_gib']}|")
    lines += ["","|组|评测卡|注意力/FFN|全 dev TMAC|相对 U4A K3|毫秒/题|峰值GiB|","|---|---|---|---|---|---|---|"]
    for a,r in summary["resources"].items():
        for k,timing in r["latency"].items():
            c = r["dev_costs"][k]
            lines.append(f"|{a}@K{k}|{r['eval_card']}|{c['attn_calls']}/{c['ffn_calls']}|{c['macs']/1e12:.5f}|"
                         f"{c['mac_ratio_vs_k3']:.4f}|{timing['ms_per_sample']}|{timing['peak_gib']}|")
    return "\n".join(lines)+"\n"


def build(run_id,arms):
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*",run_id) and run_id not in {"t101","transfer01","decision01"}
            and arms and set(arms)<=train.BRANCH.keys() and len(arms)==len(set(arms)),"Invalid run or arms")
    out = ROOT/run_id/"reports/dev42"
    require(out.resolve()==out and not out.exists(),"Existing or unsafe report")
    index = report.index_rows("dev")
    require(len(index)==len(set(r["example_id"] for r in index))==1562,"Incomplete dev index")
    groups = np.array([r["stem_group"] for r in index])
    path,base,z = rp.source("t101",42,index)
    source_cfg = read(path/"config.json")
    gold = np.array([r["answer"] for r in index])
    scores = {"U4A":{k:rank.rank_scores(z[:,k-1],gold) for k in (1,2,3)}}
    resources,shapes = {"U4A":base},{}
    for arm in arms:
        scores[arm],resources[arm] = load(run_id,arm,index,base,source_cfg,shapes)
    dev = dev_costs("U4A",[1,2,3],basis(shapes["dev_shapes"],"dev"))
    each = epoch_cost("U4A",dev,basis(shapes["train_shapes"],"train"))
    base.update(epoch_cost=each,dev_costs=dev,train_cost={k:3*v for k,v in each.items() if not k.endswith("_calls")})
    metrics,paired = analyze(scores,groups)
    summary = dict(run_id=run_id,source_run="t101",seed=42,split="dev",n=len(index),stems=len(set(groups)),
                   resources=resources,metrics=metrics,paired=paired,report_sha256=sha(Path(__file__)))
    md = render(summary)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"summary.json",summary)
    (out/"report.md").write_text(md,encoding="utf8")
    print(out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--arms",nargs="+",choices=train.BRANCH,required=True)
    args = parser.parse_args()
    build(args.run_id,args.arms)
