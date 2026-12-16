"""U2-A. Observe fixed dev rows inside the original batches; no gradients, no updates."""
import argparse
from contextlib import ExitStack
import csv
import gc
from itertools import combinations
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from attention import loop_replay as replay, momentum_train as momentum
import momentum_report as mr
import specialize_report as sr
from rank_audit import ROOT, read, report, require, sha, write

dt = replay.dt
# B0's 6..9 segment is a single-pass reference, not a recurrence.
MODELS = {"B0":("decision01",1,6,9),"E0":("decision01",3,9,18),
          "S6H":("s601",2,6,9),"T1C":("t101",3,6,9)}
ROLES = replay.ROLES
LAYER_FIELDS = ("input_rms","output_rms","update_rms","relative_update","io_cosine",
                "attention_norm","ffn_norm","adjacent_update_cosine")
WINDOW_FIELDS = ("entry_rms","raw_rms","exit_rms","update_rms","relative_update","io_cosine",
                 "drift_from_start","drift_from_first_raw","previous_update_cosine")


def model(lm,arm):
    if arm=="T1C":
        return replay.joint.ShortJoint(lm,arm)
    if arm=="S6H":
        return momentum.backbone(lm,arm)
    return dt.Decision(lm,arm)


def visits(arm):
    _,k,lo,hi = MODELS[arm]
    return ([(i,0) for i in range(lo)] + [(i,t) for t in range(1,k+1) for i in range(lo,hi+1)]
            + [(i,0) for i in range(hi+1,28)])


def sources(index,seed):
    ids = [r["example_id"] for r in index]
    y,groups = (np.array([r[key] for r in index]) for key in ("answer","stem_group"))
    shared,refs = {},{}
    for arm in ("B0","E0"):
        refs[arm],_ = sr.reference(ROOT/"decision01",arm,seed,ids,y,shared)
    _,anchor = mr.references("frozen01","decision01",seed,ids,y,groups,{})
    _,refs["S6H"] = mr.load("s601","S6H",seed,index,shared,dict(source=refs["B0"]),anchor)
    _,refs["T1C"],_ = replay.source("t101",seed,index)
    return refs


class Reduction:
    """RMS over all coordinates in a role. L2 branch norms use RMS over token norms."""
    def __init__(self,role_ids,width):
        self.mask = (role_ids[:,None,:]==torch.arange(1,len(ROLES)+1,device=role_ids.device)[None,:,None]).float()
        self.count = self.mask.sum(-1).clamp_min(1.)
        self.width = width

    def dot(self,a,b):
        return ((a*b).sum(-1)[:,None,:]*self.mask).sum(-1)

    def norm(self,a):
        return self.dot(a,a).sqrt()

    def rms(self,a):
        return self.norm(a)/(self.count*self.width).sqrt()

    def relative(self,a,b):
        return self.norm(a-b)/self.norm(b).clamp_min(1e-30)

    def cosine(self,a,b):
        if b is None:
            return torch.zeros_like(self.count)
        return (self.dot(a,b)/(self.norm(a)*self.norm(b)).clamp_min(1e-30)).clamp(-1.,1.)

    def pool(self,h):
        with torch.autocast(device_type=h.device.type,enabled=False):
            return torch.bmm(self.mask,h)/self.count[...,None]


class Observer:
    """Only the batch rows of interest are copied. Forward hooks never change outputs."""
    def __init__(self,arm,selected,roles,width):
        self.arm,self.selected = arm,selected
        self.schedule = visits(arm)
        self.r = Reduction(roles.index_select(0,selected),width)
        self.layers,self.window,self.pooled = [],[],{}
        self.pending = self.last_update = self.last_window_update = None
        self.lo,self.hi = MODELS[arm][2:]

    def pick(self,tensor):
        return tensor.index_select(0,self.selected).float()

    def attention(self,module,inputs,output):
        self.a = self.pick(output[0])

    def ffn(self,module,inputs,output):
        self.f = self.pick(output)

    def layer(self,i,inputs,output):
        idx = len(self.layers)
        layer,t = self.schedule[idx]
        require(i==layer,"Unexpected layer order")
        h,z,r = self.pick(inputs[0]),self.pick(output),self.r
        # The next layer's actual input observes Euler/heavy-ball and dtype conversion.
        if self.pending is not None:
            before,raw = self.pending
            step = h-before
            self.window.append(torch.stack((r.rms(before),r.rms(raw),r.rms(h),r.rms(step),
                r.relative(h,before),r.cosine(h,before),r.relative(h,self.start),r.relative(h,self.first),
                r.cosine(step,self.last_window_update)),dim=-1))
            self.pooled[self.hi] = r.pool(h)
            self.last_window_update = step
            self.pending = None
        if i==self.lo:
            self.entry = h
            if t==1:
                self.start = h
        delta = z-h
        self.layers.append(torch.stack((r.rms(h),r.rms(z),r.rms(delta),r.relative(z,h),
            r.cosine(h,z),r.norm(self.a)/r.count.sqrt(),r.norm(self.f)/r.count.sqrt(),
            r.cosine(delta,self.last_update)),dim=-1))
        self.last_update = delta
        if i==self.hi:
            if t==1:
                self.first = z
            self.pending = self.entry,z
        else:
            self.pooled[i] = r.pool(z)

    def attach(self,stack,net):
        for i,layer in enumerate(net.base.model.layers):
            hook = lambda module,inputs,output,i=i: self.layer(i,inputs,output)
            for mod,fn in ((layer,hook),(layer.self_attn,self.attention),(layer.mlp,self.ffn)):
                stack.enter_context(mod.register_forward_hook(fn))

    def collect(self):
        require(len(self.layers)==len(self.schedule) and len(self.window)==MODELS[self.arm][1]
                and self.pending is None and len(self.pooled)==28,"Incomplete layer observation")
        return tuple(torch.stack(seq,dim=1).cpu().numpy() for seq in
                     (self.layers,self.window,[self.pooled[i] for i in range(28)]))


@torch.no_grad()
def observe(net,arm,ds,buckets,sample,original):
    batches,y,_ = ds
    net.eval()
    n,width = len(sample),net.hidden_size
    output = [np.empty((n,d,len(ROLES),f),np.float32) for d,f in
              ((len(visits(arm)),len(LAYER_FIELDS)),(MODELS[arm][1],len(WINDOW_FIELDS)),(28,width))]
    lookup = {int(row):j for j,row in enumerate(sample)}
    z = np.full((len(y),4),np.nan,np.float32)
    seen = []
    for (x,pos,ix),roles in zip(batches,buckets,strict=True):
        indices = ix.tolist()
        rows = [i for i,q in enumerate(indices) if q in lookup]
        dest = [lookup[indices[i]] for i in rows]
        with ExitStack() as stack:
            if rows:
                observer = Observer(arm,torch.tensor(rows,device=x.device),roles,width)
                observer.attach(stack,net)
            with dt.autocast_ctx(x.device):
                logits = net(x,pos,MODELS[arm][1])
        z[indices] = logits.float().cpu().numpy()
        if rows:
            for a,v in zip(output,observer.collect(),strict=True):
                a[dest] = v
            seen.extend(dest)
            del observer
    require(sorted(seen)==list(range(n)) and all(np.isfinite(v).all() for v in output),"Sample alignment")
    require(np.isfinite(z).all() and np.array_equal(z,original),f"{arm} primary logits differ from archive")
    return z[sample],*output


def gram(x):
    x = np.asarray(x,dtype=np.float64)
    centered = x-x.mean(0)
    k = centered@centered.T
    norm = np.linalg.norm(k)
    return k/norm if norm else None


def align(pooled,counts):
    """Matched physical depth, last visit, with the effective state at each loop boundary."""
    rows = []
    for i in range(28):
        for j,name in enumerate(ROLES):
            mask = counts[:,j]>0
            if mask.sum()<2:
                continue
            xs = {a:t[mask,i,j].astype(np.float64) for a,t in pooled.items()}
            grams = {a:gram(x) for a,x in xs.items()}
            for a,b in combinations(xs,2):
                x,y = xs[a],xs[b]
                scale = np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-30)
                cka = None if grams[a] is None or grams[b] is None else float((grams[a]*grams[b]).sum())
                rows.append(dict(layer=i,role=name,model_a=a,model_b=b,n=int(mask.sum()),
                                 cosine=float(((x*y).sum(1)/scale).mean()),linear_cka=cka))
    return rows


def averages(arm,layers,windows,counts):
    for label,tensor,fields in (("layer",layers,LAYER_FIELDS),("window",windows,WINDOW_FIELDS)):
        for i in range(tensor.shape[1]):
            layer,t = visits(arm)[i] if label=="layer" else (MODELS[arm][3],i+1)
            for j,role in enumerate(ROLES):
                mask = counts[:,j]>0
                if not mask.any():
                    continue
                stats = dict(zip(fields,tensor[mask,i,j].mean(0,dtype=np.float64).tolist(),strict=True))
                if i==0:
                    stats[fields[-1]] = None
                yield label,dict(arm=arm,call=i+1,layer=layer,step=t,role=role,n=int(mask.sum()),**stats)


def render(summary):
    lines = ["# U2-A · 循环与分支观测", "",
             "种子 42，开发集零起始行号 0、12、…、1560，共 131 题。四个模型在原批次形状下均逐值复现"
             "全开发集主预算分数。样本固定，结果仅作描述性诊断，不表示因果分工。", "",
             "B0 的第 6–9 层作为单遍参照。E0 使用第 9–18 层，S6H 与 T1C 使用第 6–9 层。层号从 0 起。"
             "入口和出口为实际隐藏状态。原始输出指整块计算后、更新前的状态。漂移以第一轮输入或第一轮原始输出为基准。",
             "", "|模型|轮次|位置|题数|入口RMS|原始RMS|出口RMS|更新RMS|相对更新|相对起点漂移|相对首过漂移|相邻轮更新余弦|",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def fmt(v):
        return "—" if v is None else f"{v:.6f}"
    for r in summary["windows"]:
        vals = "|".join(fmt(r[k]) for k in WINDOW_FIELDS if k!="io_cosine")
        lines.append(f"|{r['arm']}|{r['step']}|{r['role']}|{r['n']}|{vals}|")
    lines += ["", "## 相同物理层的线性 CKA", "",
              "每题每种位置先取 token 向量均值，按题中心化，再计算归一化 Gram 矩阵的 Frobenius 内积。"
              "重复层取最后一次调用，窗口末层采用实际更新后的出口。表列决策位的若干边界，"
              "全部层、角色及逐题向量余弦均值见 `alignment.csv`。",
              "", "|层|模型对|题数|线性 CKA|余弦|", "|---|---|---|---|---|"]
    for r in summary["alignment"]:
        if r["role"]=="decision" and r["layer"] in (5,8,9,18,27):
            lines.append(f"|{r['layer']}|{r['model_a']} / {r['model_b']}|{r['n']}|"
                         f"{fmt(r['linear_cka'])}|{fmt(r['cosine'])}|")
    lines += ["", "`layers.csv` 按实际调用顺序列出各层输入输出、更新和相邻更新余弦、注意力及 FFN 输出范数。"
              "分支范数为每题该角色的 token L2 范数的均方根。RMS 和余弦在每题角色的所有坐标上计算，再按题平均。"
              "不含该角色的题目不参与平均。第一轮没有前次更新，余弦留空。"
              "`windows.csv` 记录实际整块增量，`observations.npz` 保留逐题数值及原序索引。",
              "", "题干和问题取与原文非空字符区间相交的 token，不含指令及独立换行。"
              "选项包含 A–D 标记，决策位仅最后一个有效 token。带钩子前向不作延迟比较。"]
    return "\n".join(lines)+"\n"


def run(args):
    out = dt.tr.run_dir(args.run_id,"observe",args.seed)
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*",args.run_id) and
            args.run_id not in {v[0] for v in MODELS.values()} and out.resolve()==out and not out.exists(),
            "Invalid or existing run")
    device = replay.setup(args.seed)
    rows = replay.dev_rows()
    index = dt.check_dev(rows)
    refs = sources(index,args.seed)
    sample = np.arange(0,len(index),12)
    require(len(index)==1562 and len(sample)==131,"Unexpected dev population")
    ids = np.array([r["example_id"] for r in index])
    groups = np.array([r["stem_group"] for r in index])
    arrays = dict(sample=sample,ids=ids[sample],groups=groups[sample],roles=np.array(ROLES),
                  layer_fields=np.array(LAYER_FIELDS),window_fields=np.array(WINDOW_FIELDS))
    layers,windows,pooled = [],[],{}
    info = dt.provenance(device,dt.ARMS["B0"])
    for i,(arm,(run_id,k,_,_)) in enumerate(MODELS.items()):
        folder = dt.tr.run_dir(run_id,arm,args.seed)
        ref = refs[arm]
        require(all(ref["source_sha256"][key]==value for key,value in info["source_sha256"].items()),
                "Base code mismatch")
        dt._check_provenance(read(folder/"config.json"),dict(info,source_sha256=ref["source_sha256"]))
        with np.load(folder/"dev.npz",allow_pickle=False) as f:
            original = f["logits"][:,k-1]
        tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
        net = dt.reload_model(model(lm,arm).to(device),folder/"best.pt").requires_grad_(False)
        if i==0:
            ds = dt.make_batches(rows,tok,device)
            buckets,all_counts = replay.role_batches(rows,tok,ds[0])
            counts = all_counts[sample]
            arrays.update(role_counts=counts,gold=ds[1].cpu().numpy()[sample],
                          batch_shapes=np.array([list(x.shape) for x,_,_ in ds[0]]))
        logits,a,b,pooled[arm] = observe(net,arm,ds,buckets,sample,original)
        arrays.update({arm+"_logits":logits,arm+"_layers":a,arm+"_windows":b,
                       arm+"_visits":np.array(visits(arm))})
        for name,row in averages(arm,a,b,counts):
            (layers if name=="layer" else windows).append(row)
        print(arm,"exact",len(index),"observed",len(sample),flush=True)
        del lm,net
        gc.collect()
        torch.cuda.empty_cache()
    alignment = align(pooled,counts)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"observations.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    for name,table in (("layers",layers),("windows",windows),("alignment",alignment)):
        with (out/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    summary = dict(run_id=args.run_id,seed=args.seed,n=len(sample),split="dev",exact_full_dev=True,
                   models=MODELS,training_updates=0,ids=ids[sample].tolist(),sample=sample.tolist(),
                   role_definition=replay.ROLE_DEFINITION,source=refs,provenance=info,index_sha256=sha(report.INDEX),
                   code_sha256={**replay.code_hashes(),"loop_observe.py":sha(Path(__file__))},
                   windows=windows,alignment=alignment)
    (out/"report.md").write_text(render(summary),encoding="utf8")
    summary["files_sha256"] = {p.name:sha(p) for p in sorted(out.iterdir())}
    write(out/"summary.json",summary)
    print(out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--seed",type=int,choices=[42],default=42)
    run(parser.parse_args())
