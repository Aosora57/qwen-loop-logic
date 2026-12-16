"""T0-C. Read verified dev logits, compute paired diagnostics and write a fresh report."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
QA = HERE.parents[1]
sys.path[:0] = [str(HERE), str(QA)]
import corpus
from rank_audit import ROOT, require, report, read, sha, write

ARMS = ["B0", "E0", "R3B", "S4J", "S4U", "S4A", "S6E", "S6H", "S6M"]
SEEDS = [42, 43, 44]
BUDGETS = {a: 1 if a == "B0" else 2 if a.startswith("S6") else 3 for a in ARMS}
TAG = "dev42-44"
CONDITIONS = "如果|只有|只要|除非|假如|倘若|若|一旦|仅当"
TYPES = {"削弱": "削弱|反驳|质疑|驳斥", "支持": "支持|加强|增强|补强",
         "假设": "假设|前提|预设", "解释": "解释|说明上述|解释上述",
         "评价": "评价|评估|漏洞|缺陷|谬误", "推导": "推出|推断|得出|必然|一定|不可能|可能为真"}
CONF = [.5, .8, .95]
MARGIN = [1., 2., 4.]


def validate(arrays, meta, index, source):
    n = len(index)
    ids = np.array([r["example_id"] for r in index])
    gold = np.array([r["answer"] for r in index])
    groups = np.array([r["stem_group"] for r in index])
    require(n == len(set(ids)) and n > 0, "Invalid dev index")
    report._expect(meta, run_id=source, split="dev", seeds=SEEDS, arms=ARMS, budgets=BUDGETS,
                   n=n, stems=len(set(groups)))
    for k, expected in dict(ids=ids, gold=gold, groups=groups, seeds=SEEDS, arms=ARMS).items():
        require(arrays[k].dtype.kind == np.asarray(expected).dtype.kind and
                np.array_equal(arrays[k], expected), f"Invalid {k}")
    for k in ("low", "deep"):
        z = arrays[k]
        require(z.dtype == np.float32 and z.shape == (len(ARMS), len(SEEDS), n, 4)
                and np.isfinite(z).all(), f"Invalid {k} logits")
    require(np.array_equal(arrays["low"][0], arrays["deep"][0]), "B0 scores differ")


def load(folder, source, index):
    meta = read(folder/"summary.json")
    require(meta["scores_sha256"] == sha(folder/"scores.npz"), "scores.npz checksum mismatch")
    with np.load(folder/"scores.npz", allow_pickle=False) as data:
        arrays = dict(data)
    validate(arrays, meta, index, source)
    return arrays, meta["scores_sha256"]


def aligned_rows(index):
    by_id = {r["example_id"]: r for r in index}
    rows = [r for r in corpus.raw("dev") if str(r["example_id"]) in by_id]
    keys = [corpus.key(r) for r in rows]
    groups = {k: i for i,k in enumerate(sorted(set(keys)))}
    require(len(by_id) == len(rows) == len(index) == 1562, "Unexpected dev population")
    require(all((str(r["example_id"]), r["answer"], groups[key]) ==
                (x["example_id"], x["answer"], x["stem_group"])
                for r, x, key in zip(rows, index, keys)), "Dev IDs, labels or stems differ")
    return rows


def text_features(rows, tok=None):
    import extract
    if tok is None:
        tok = extract.AutoTokenizer.from_pretrained(str(QA/"model"), local_files_only=True)
    lengths = np.array([len(toks) for toks, _ in extract.prepare(rows, tok)])
    counts = np.array([len(re.findall(CONDITIONS, r["text"])) for r in rows])
    kinds = np.array([next((name for name, regex in TYPES.items() if re.search(regex, r["question"])),
                           "其他") for r in rows])
    return dict(tokens=lengths, conditions=counts, question=kinds)


def uncertainty(z):
    z = np.sort(z.astype(np.float64), axis=-1)
    return 1/np.exp(z-z[..., -1:]).sum(-1), z[..., -1]-z[..., -2]


def events(b, l, d):
    code = b.astype(int)*4 + l*2 + d
    return dict(low_error=~l, deep_error=~d, self_fix=~l & d, self_break=l & ~d,
                b0_fix=~b & d, b0_break=b & ~d, new001=code == 1, damage110=code == 6)


def overlap(scope, event, labels, masks):
    union = int(np.logical_or.reduce(masks).sum())
    inter = int(np.logical_and.reduce(masks).sum())
    return dict(scope=scope, event=event, members="/".join(map(str,labels)),
                sizes="/".join(str(int(m.sum())) for m in masks), intersection=inter, union=union,
                jaccard=inter/union if union else None)


def sets(arrays, low, deep):
    """Both error sets and paired transitions. Consensus relates to events, not averaged logits."""
    groups, ids = arrays["groups"], arrays["ids"]
    registry = {a: events(low[0], low[i], deep[i]) for i,a in enumerate(ARMS)}
    jac, stable, memberships = [], [], []
    for arm, metrics in registry.items():
        for event, masks in metrics.items():
            if arm == "B0" and event not in ("low_error", "deep_error"):
                continue
            for i, j in itertools.combinations(range(3), 2):
                jac.append(overlap(f"seeds:{arm}", event, [SEEDS[i], SEEDS[j]], masks[[i,j]]))
            jac.append(overlap(f"seeds:{arm}", event, SEEDS, masks))
            count = masks.sum(0)
            stable.append(dict(arm=arm, event=event, seed42=int(masks[0].sum()), seed43=int(masks[1].sum()),
                               seed44=int(masks[2].sum()), union=int((count>0).sum()),
                               at_least_two=int((count>=2).sum()), all_three=int((count==3).sum())))
            for i in np.flatnonzero(count):
                memberships.append(dict(arm=arm, event=event, id=ids[i], stem_group=groups[i],
                                        seeds="".join("1" if b else "0" for b in masks[:,i]), count=count[i]))
    for j,seed in enumerate(SEEDS):
        # Across endpoints, including each model's own shallow/deep error overlap.
        for a,b in itertools.product(ARMS,repeat=2):
            jac.append(overlap(f"models:{seed}", "low_error_vs_deep_error", [a,b],
                               [registry[a]["low_error"][j],registry[b]["deep_error"][j]]))
    for event in registry["B0"]:
        arms = ARMS if event in ("low_error","deep_error") else ARMS[1:]
        for seed in [*SEEDS, "2of3", "3of3"]:
            masks = {a: registry[a][event][SEEDS.index(seed)] if seed in SEEDS else
                     registry[a][event].sum(0) >= int(seed[0]) for a in arms}
            for subset in [*itertools.combinations(arms,2), arms]:
                jac.append(overlap(f"models:{seed}", event, subset, [masks[a] for a in subset]))
    return jac, stable, memberships


def strata(features, conf, gap, i):
    shape = conf[i].shape
    yield "all", "all", np.ones(shape, bool)
    q = np.quantile(features["tokens"], [.25,.5,.75])
    for name, x, cuts in (("tokens",features["tokens"],q), ("conditions",features["conditions"],[1,2]),
                           ("b0_conf",conf[0],CONF), ("b0_gap",gap[0],MARGIN),
                           ("k1_conf",conf[i],CONF), ("k1_gap",gap[i],MARGIN)):
        # Include the threshold itself in the higher band. Never split tied values.
        bucket = np.searchsorted(cuts, x, side="right")
        bounds = [0, *cuts, "∞"]
        for j, (left,right) in enumerate(zip(bounds, bounds[1:])):
            yield name, f"[{left},{right})", np.broadcast_to(bucket == j, shape)
    for label in [*TYPES, "其他"]:
        yield "question", label, np.broadcast_to(features["question"] == label, shape)


EFFECTS = ("low_b0", "deep_low", "deep_b0", "net_recovery", "net_new")
REPS = 2000


def decompose(b, l, d):
    code = 4*b.astype(int) + 2*l + d
    u = l.astype(int)-b
    v = d.astype(int)-l
    recovery = (code == 5).astype(int) - (code == 6)
    new = (code == 1).astype(int) - (code == 2)
    require(np.array_equal(v, recovery+new), "Invalid B/L/D decomposition")
    return code, np.stack([u,v,u+v,recovery,new], axis=-1)


def estimates(mask, effects, groups, reps=REPS):
    """Jointly resample numerator and denominator for strata varying with seed."""
    n = int(mask.sum())
    present = mask.any(0)
    _, g = np.unique(groups[present], return_inverse=True)
    m = int(g.max())+1 if n else 0
    small = m < 30
    out = dict(items=int(present.sum()), stems=m, exposures=n, small=small)
    totals = (effects*mask[...,None]).sum(0)
    by_group = np.zeros((m,len(EFFECTS)+1), np.int64)
    np.add.at(by_group, g, np.column_stack([mask.sum(0),totals])[present])
    if m > 1:
        rng = np.random.default_rng(62194)
        boot = []
        # Sum over seeds before sampling. Each draw keeps all rows of a sampled stem.
        for start in range(0,reps,125):
            draw = rng.integers(m, size=(min(125,reps-start),m))
            weights = np.bincount((draw + m*np.arange(len(draw))[:,None]).ravel(),
                                  minlength=draw.size).reshape(draw.shape)
            samples = weights @ by_group
            boot.append(100*samples[:,1:]/samples[:,:1])
        bounds = np.percentile(np.vstack(boot),[2.5,97.5],axis=0).round(4).tolist()
    for k, key in enumerate(EFFECTS):
        total = int(totals[:,k].sum())
        out[key+"_net"] = total
        out[key+"_pp"] = round(100*total/n,4) if n else None
        out[key+"_lo"] = bounds[0][k] if m > 1 else None
        out[key+"_hi"] = bounds[1][k] if m > 1 else None
    return out


def stratify(a, features, low, deep, conf, gap, reps=REPS):
    b, groups = low[0], a["groups"]
    results, by_seed, individual = [], [], []
    for i, arm in enumerate(ARMS[1:],1):
        l, d = low[i], deep[i]
        code, effects = decompose(b,l,d)
        for j,seed in enumerate(SEEDS):
            for h,item in enumerate(a["ids"]):
                individual.append(dict(arm=arm,seed=seed,id=item,stem_group=groups[h],gold=a["gold"][h],
                                       bld=f"{code[j,h]:03b}", b0_conf=conf[0,j,h], b0_gap=gap[0,j,h],
                                       k1_conf=conf[i,j,h], k1_gap=gap[i,j,h],
                                       **{name:v[h] for name,v in features.items()}))
        for name, band, mask in strata(features,conf,gap,i):
            cell = dict(arm=arm,feature=name,band=band)
            counts = np.stack([np.bincount(c[m],minlength=8) for c,m in zip(code,mask)])
            def row(n):
                return {**cell, **{f"n{k:03b}":int(c) for k,c in enumerate(n)},
                        "b0_correct":int(n[4:].sum()), "low_correct":int(n[[2,3,6,7]].sum()),
                        "deep_correct":int(n[1::2].sum()), "self_fix":int(n[1]+n[5]),
                        "self_break":int(n[2]+n[6]), "b0_fix":int(n[1]+n[3]), "b0_break":int(n[4]+n[6]),
                        "oracle_only_b0_or_deep":int(n.sum()-n[0]-n[2]),
                        "oracle_only_low_or_deep":int(n.sum()-n[0]-n[4]),
                        "oracle_only_any":int(n.sum()-n[0])}
            for j,seed in enumerate(SEEDS):
                by_seed.append(dict(**row(counts[j]),seed=seed, exposures=int(mask[j].sum())))
            results.append(dict(**row(counts.sum(0)), **estimates(mask,effects,groups,reps)))
    return results, by_seed, individual


def csv_out(folder, name, rows, empty_header):
    with (folder/name).open("x",encoding="utf8",newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]) if rows else empty_header)
        writer.writeheader()
        writer.writerows(rows)


def render(meta):
    lines = ["# T0-C · 浅深错误与题目特征", "",
             "**仅限离线诊断。Oracle 取答对集合的并集，需要真实标签，不能用于推理或充当可部署成绩。**",
             "", f"输入来自 `{meta['source_run']}`。仅分析开发集 {meta['n']} 题、{meta['stems']} 个题干组，"
             "种子 42、43、44。B 表示 B0，L 表示同组 K1，D 表示主预算（S6 为 K2，其余循环组为 K3）。"
             "S6 未直接监督 K1。这里的模型差异包含训练差异，不能单独解释为推理机制或遗忘。", "",
             "## 种子间稳定性", "",
             "下表为至少 2 个种子发生 / 全部 3 个种子发生的题数。001 指 B、L 都错而 D 对，110 指 B、L 都对而 D 错。"
             "各组先按同一种子的答案确定事件，再按题号取交集。", "",
             "|组|L→D 改对|L→D 改错|B→D 改对|B→D 改错|001 新正确|110 破坏|",
             "|---|---|---|---|---|---|---|"]
    stable = {(r["arm"],r["event"]):r for r in meta["stability"]}
    for arm in ARMS[1:]:
        vals = [stable[arm,e] for e in ("self_fix","self_break","b0_fix","b0_break","new001","damage110")]
        lines.append("|"+arm+"|"+"|".join(f"{v['at_least_two']} / {v['all_three']}" for v in vals)+"|")
    lines += ["", "### 浅、深错误集合交并", "",
              "每格为三种子的交集题数 / 并集题数 / Jaccard。跨模型按同种子与事件共识分别计算。"
              "空并集的比率留空。", "", "|组|浅错|深错|", "|---|---|---|"]
    for arm in ARMS:
        vals = [stable[arm,e] for e in ("low_error","deep_error")]
        lines.append("|"+arm+"|"+"|".join(f"{v['all_three']} / {v['union']} / " +
                     (f"{v['all_three']/v['union']:.3f}" if v["union"] else "—") for v in vals)+"|")
    lines += ["", "## 分组与区间", "",
              f"沿用模型真实提示及本地分词器，含系统模板和作答后缀，不截断、不填充。长度四分位分界为 {meta['token_cuts']}。"
              f"题干条件词按 `{CONDITIONS}` 非重叠计数，分为 0、1、2+。"
              "原始开发集无人工题型。问题文本按以下顺序取第一个匹配的代理类别，未命中保留为其他。"
              "两类代理都不代表真实逻辑结构。", "",
              *[f"- {key}（{expr}）" for key,expr in TYPES.items()], "",
              f"B0 与各自 K1 按每个种子的最大 softmax {CONF}、前两名 logit 差 {MARGIN} 分层，"
              "所有区间左闭右开。样本量列出独立题数、题干组数和题次。不同种子可能落入不同档位。"
              "先按题汇总入组指示和带符号的正确性差，按入组题次求比率。"
              f"以题干组为单位配对有放回重采样 {meta['reps']} 次（62194），取 95% 百分位区间。"
              "少于 30 个题干组标 *，不足两组不报区间。区间不含训练随机性，未校正多重比较。"
              "开发集多次参与选轮和比较，以下均为描述性分析。未读取测试集。", "",
              "ΔD−B = ΔL−B + ΔD−L。深浅差可拆为净恢复（101−110）和净新增（001−010）。"
              "效果及区间单位为百分点。完整八状态、分种子结果和三类离线 Oracle 见 CSV。"]
    def fmt(row,key):
        x, lo, hi = (row[key+s] for s in ("_pp","_lo","_hi"))
        if x is None:
            return "—"
        return f"{x:+.2f}" + (f" [{lo:+.2f}, {hi:+.2f}]" if lo is not None else "")
    for arm in ARMS[1:]:
        lines += ["",f"### {arm}", "", "|分层|区间或类别|题/题干组/题次|001/110|L−B|D−L|D−B|",
                  "|---|---|---|---|---|---|---|"]
        for r in meta["strata"]:
            if r["arm"] == arm:
                size = f"{r['items']}/{r['stems']}/{r['exposures']}" + ("*" if r["small"] else "")
                lines.append(f"|{r['feature']}|{r['band']}|{size}|{r['n001']}/{r['n110']}|"
                             + "|".join(fmt(r,k) for k in EFFECTS[:3])+"|")
    lines += ["", "## 明细文件", "",
              "- `jaccard.csv` 列出各组跨种子、各种子跨模型及共识集合的交并和 Jaccard。",
              "- `stability.csv` 汇总事件数。`event_ids.csv` 按题号列出至少一次事件，seeds 位依次为 42、43、44。"
              "`repeat_ids.csv` 仅保留至少两次的事件，count 为 3 即三次共同发生。",
              "- `features.csv` 记录题号、真实未填充长度、代理特征、初始置信度和差距及 B/L/D 三位状态。",
              "- `strata.csv` 与 `by_seed.csv` 给出合并和逐种子分层。oracle_only 列为离线并集题次。"]
    return "\n".join(lines)+"\n"


def export(out, source, run, a, text, hashes, reps=REPS):
    out.mkdir(parents=True, exist_ok=False)
    low, deep = (a[k].argmax(-1) == a["gold"] for k in ("low","deep"))
    jac, stable, membership = sets(a,low,deep)
    strata_rows, seed_rows, individual = stratify(a,text,low,deep,*uncertainty(a["low"]),reps)
    for name, rows in (("jaccard",jac),("stability",stable),("event_ids",membership),
                       ("repeat_ids",[r for r in membership if r["count"]>=2]),
                       ("strata",strata_rows),("by_seed",seed_rows),("features",individual)):
        csv_out(out,name+".csv",rows, ["arm","event","id","stem_group","seeds","count"])
    meta = dict(run_id=run,source_run=source,split="dev",n=len(a["ids"]),stems=len(set(a["groups"])),
                arms=ARMS,seeds=SEEDS,budgets=BUDGETS,source_sha256=hashes,
                bootstrap_seed=62194,reps=reps,token_cuts=np.quantile(text["tokens"],[.25,.5,.75]).tolist(),
                confidence_cuts=CONF,margin_cuts=MARGIN,condition_proxy=CONDITIONS,question_proxy=TYPES,
                stability=stable,strata=strata_rows,oracle="offline only, requires labels")
    (out/"report.md").write_text(render(meta),encoding="utf8")
    meta["files_sha256"] = {p.name:sha(p) for p in sorted(out.iterdir())}
    write(out/"summary.json",meta)
    return meta


def build(source_run,run_id):
    require(source_run != run_id and all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",s)
            for s in (source_run,run_id)), "Invalid run ID")
    src,out = (ROOT/s/"reports"/TAG for s in (source_run,run_id))
    require(out.resolve() == out and not out.exists(), "Unsafe or existing output")
    index = report.index_rows("dev")
    rows = aligned_rows(index)
    arrays, digest = load(src,source_run,index)
    hashes = {"scores.npz":digest,"summary.json":sha(src/"summary.json"),
              "eval_index.csv":sha(report.INDEX),"dev_zh.txt":sha(QA/"data/dev_zh.txt"),
              "extract.py":sha(QA/"extract.py"),"baseline_features.py":sha(Path(__file__))}
    files = read(QA/"repo.json")["Data"]["Files"]
    for f in files:
        if f["Path"] in ("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","config.json"):
            name = f["Path"]
            hashes[name] = sha(QA/"model"/name)
            require(hashes[name] == f["Sha256"], "Tokenizer checksum mismatch")
    text = text_features(rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp)/TAG
        export(staging,source_run,run_id,arrays,text,hashes)
        require(not out.exists(), "Refusing to overwrite output")
        staging.rename(out)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run",default="t0audit01")
    parser.add_argument("--run-id",default="t0features01")
    build(**vars(parser.parse_args()))
