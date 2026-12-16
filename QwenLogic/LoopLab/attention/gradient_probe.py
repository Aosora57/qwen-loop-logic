"""U2-D. Measure unweighted K1/K3 gradients without optimizer state or updates."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from attention import short_joint as joint
import validation_report as audit
from verify_decision import check, match, digest, read

dt = joint.dt
BATCHES = (0, 38, 76, 114, 152, 190, 228, 266)
LIMIT = 2350
LAYERS = tuple(f"layer{i:02d}" for i in range(28))
REGIONS = dict(prefix=LAYERS[:6], window=LAYERS[6:10], suffix=LAYERS[10:],
               readout=("tied", "norm"))
ATOMS = (*LAYERS, "tied", "norm")
ORDER = ("global", *REGIONS, "tied", "norm", *LAYERS)


def part(name):
    if name in ("base.model.embed_tokens.weight", "base.lm_head.weight"):
        return "tied"
    if name == "base.model.norm.weight":
        return "norm"
    m = re.fullmatch(r"base\.model\.layers\.(\d+)\..+", name)
    check(m and int(m[1]) < 28, f"Unknown tensor {name}")
    return LAYERS[int(m[1])]


def metrics(e1, e3, dot):
    check(e1 >= 0 and e3 >= 0 and all(map(math.isfinite, (e1, e3, dot))), "Nonfinite gradient")
    n1, n3 = math.sqrt(e1), math.sqrt(e3)
    check(abs(dot) <= (1+1e-7)*n1*n3, "Invalid gradient inner product")
    cosine = max(-1., min(1., dot/(n1*n3))) if n1 and n3 else None
    return dict(energy1=e1, energy3=e3, norm1=n1, norm3=n3, dot=dot, cosine=cosine,
                conflict=None if cosine is None else cosine < 0,
                joint_norm=.5*math.sqrt(max(0., e1 + e3 + 2*dot)))


@torch.no_grad()
def measure(net, first):
    # named_parameters deduplicates the tied embedding. Accumulate scalar
    # products in FP64 using chunks to bound scratch space for the embedding.
    values = defaultdict(list)
    counts = defaultdict(int)
    for name, p in net.named_parameters():
        bucket = part(name)
        counts[bucket] += p.numel()
        a, b = first[name], p.grad
        check(b is not None and a.shape == b.shape == p.shape, "Missing gradient")
        for l, r in zip(a.reshape(-1).split(1 << 21), b.reshape(-1).split(1 << 21), strict=True):
            x, y = l.double(), r.double()
            values[bucket].append(torch.stack([(x*x).sum(), (y*y).sum(), (x*y).sum()]))
    check(set(values) == set(ATOMS), "Incomplete model")
    totals = {k: torch.stack(v).sum(0) for k,v in values.items()}
    for label, keys in dict(**REGIONS, **{"global": ATOMS}).items():
        totals[label] = torch.stack([totals[k] for k in keys]).sum(0)
        counts[label] = sum(counts[k] for k in keys)
    raw = torch.stack([totals[k] for k in ORDER]).cpu().tolist()
    return {k: dict(parameters=counts[k], **metrics(*row)) for k,row in zip(ORDER, raw, strict=True)}


def branch(net, ds, batch, k, limit=LIMIT):
    bs, y, _ = ds
    x, pos, ix = bs[batch]
    size = max(1, limit//x.shape[1])
    net.zero_grad(set_to_none=True)
    losses = []
    for start in range(0, len(ix), size):
        sel = slice(start, start+size)
        with dt.autocast_ctx(x.device):
            value = joint.transfer.loss(net(x[sel], pos[sel], k), y[ix[sel]]).sum()/len(ix)
        value.backward()
        losses.append(value.detach())
    loss = float(torch.stack(losses).double().sum())
    check(math.isfinite(loss) and all(p.grad is not None for p in net.parameters()), "Bad loss or disconnected gradient")
    return loss


def compare(net, ds, batch, limit=LIMIT):
    net.check_tied()
    check(net.training and all(p.requires_grad for p in net.parameters()), "Expected full train mode")
    before = [(id(p), p._version) for p in net.parameters()]
    try:
        loss1 = branch(net, ds, batch, 1, limit)
        first = {name: p.grad.detach() for name,p in net.named_parameters()}
        loss3 = branch(net, ds, batch, 3, limit)
        result = measure(net, first)
    finally:
        net.zero_grad(set_to_none=True)
    check(before == [(id(p), p._version) for p in net.parameters()], "Weights changed")
    return loss1, loss3, result


def aggregate(records):
    valid = [r["cosine"] for r in records if r["cosine"] is not None]
    pooled = metrics(*(math.fsum(r[key] for r in records) for key in ("energy1", "energy3", "dot")))
    negative = sum(c < 0 for c in valid)
    return dict(parameters=records[0]["parameters"], batches=len(records), valid=len(valid),
                negative=negative, conflict_rate=negative/len(valid) if valid else None,
                mean_cosine=statistics.mean(valid) if valid else None, pooled_cosine=pooled["cosine"],
                **{key: statistics.mean(r[key] for r in records) for key in ("norm1", "norm3", "joint_norm", "dot")})


def inputs(source_run, seed):
    lock = audit.locked(audit.ROOT)
    match(lock, batch=source_run)
    check(seed == 46, "U2-D requires seed 46")
    src = dt.tr.run_dir(source_run, "T1C", seed)
    cfg, train = [read(src/path) for path in ("config.json", "train.json")]
    hashes = {path: digest(src/path) for path in ("config.json", "train.json", "best.pt", "probes/summary.json")}
    for row in (cfg, train):
        match(row, run_id=source_run, arm="T1C", seed=46, smoke=False, short=False, deterministic=True)
    check({k:v for k,v in cfg.items() if k not in ("run_id", "seed", "environment")} == lock["arms"]["T1C"],
          "Unexpected training recipe")
    match(train, updates=801, micro_scale=1., selection_k=3, config_sha256=hashes["config.json"],
          checkpoint_sha256=hashes["best.pt"], layer_tokens=2499425*64*3)
    check(len(train["history"]) == 3 and train["chosen"] in (1, 2, 3), "Incomplete schedule")
    for i,row in enumerate(train["history"], 1):
        match(row, epoch=i, layer_tokens=2499425*64, budget_hist=[0,267,0,267,0])
        audit.joint.tr.validate_aux("S4J", row)
    uuid = audit.joint.card(cfg["environment"])
    check(uuid in (audit.joint.GPU3, audit.joint.GPU4), "Unexpected training card")
    meta = audit.capture(src, source_run, seed, dict(sha256=hashes, train_card=audit.joint.CARDS[uuid], train_gpu=uuid))
    return src, cfg, train, hashes, meta


def sample(ds, rows):
    batches, _, nt = ds
    check(len(rows) == 12126 and len(batches) == 267 and nt == 2492412 and
          sum(x.numel() for x, _, _ in batches) == 2499425, "Training batches differ")
    result = []
    for batch in BATCHES:
        x, _, ix = batches[batch]
        indices = ix.tolist()
        result.append(dict(batch=batch, n=len(indices), length=x.shape[1], micro_size=max(1, LIMIT//x.shape[1]),
                           row_indices=indices, ids=[str(rows[i]["example_id"]) for i in indices]))
    return result


def verify_state(net, path):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    current = net.state_dict()
    check(saved.keys() == current.keys(), "Snapshot names differ")
    for name, value in current.items():
        check(saved[name].dtype == value.dtype == torch.bfloat16 and
              torch.equal(value.detach().cpu(), saved[name]), f"Weight mismatch: {name}")


def render(summary):
    lines = ["# U2-D · 固定训练批 K1 与 K3 梯度", "",
             f"T1C 种子 46，物理卡 {summary['card']['physical_index']}。长度分组后、重排前的批序号 " +
             "、".join(map(str, BATCHES)) + "。不执行优化器更新，三次快照分别回读逐值核验。", "",
             "每个分支单独使用 CE + 0.5 Brier 的原批平均损失，微批上限 2,350 个填充 token，"
             "BF16 权重及梯度，按训练顺序累加，FP64 统计。报告裁剪前、分支未加权的梯度。"
             "联合范数为两梯度算术均值的范数，联合反传的 BF16 舍入可能不同。", "",
             "prefix 为层 0–5，window 为层 6–9，suffix 为层 10–27。readout 汇总最终 RMSNorm 和词嵌入共享权重。"
             "tied 包含输入与读出两端的合计贡献，全局仅计一次。层与分区分别列示。", "",
             "各批等权。余弦遇零范数记为缺失，负向比例分母为有效批数。拼接余弦由各批内积和两侧平方范数分别求和计算。"
             "这些固定批上的冲突不能代表训练全过程或证明泛化机制。", ""]
    def fmt(x):
        return "—" if x is None else f"{x:.6g}"
    for step, entries in summary["steps"].items():
        lines.extend([f"## 第 {step} 步", "", "|部位|K1范数|K3范数|联合范数|内积|平均余弦|拼接余弦|负向/有效|负向比例|",
                      "|---|---|---|---|---|---|---|---|---|"])
        for key, row in entries.items():
            parts = [fmt(row[k]) for k in ("norm1", "norm3", "joint_norm", "dot", "mean_cosine", "pooled_cosine")]
            lines.append("|"+"|".join([key, *parts, f"{row['negative']}/{row['valid']}", fmt(row["conflict_rate"])])+"|")
        lines.append("")
    return "\n".join(lines)


def run(run_id, source_run, seed):
    from attention.preservation_timing import card
    gpu = card()
    check(audit.joint.CARDS[gpu["uuid"]] == gpu["physical_index"] in (3, 4), "Unexpected GPU")
    out = dt.tr.run_dir(run_id, "T1C", seed)
    check(run_id not in (source_run, "reference") and out.resolve() == out and not out.exists(), "Need new output")
    src, cfg, train, hashes, snapshots = inputs(source_run, seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    random.seed(seed)
    device = dt.select_device(False)
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "Single GPU required")
    info = joint.transfer.provenance(device, joint.ARMS["T1C"])
    path = HERE/"short_joint.py"
    info["source_sha256"][str(path.relative_to(dt.tr.ROOT))] = digest(path)
    dt._check_provenance(cfg, info)
    match(info["environment"], visible_devices_env=gpu["uuid"])
    check(joint.transfer.TOKEN_LIMIT["S4"] == LIMIT, "Microbatch limit changed")
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    # Use the original loader for the locked split deduplication. Only train
    # enters batching, selection and loss.
    rows = dt.tr.load_chinese_splits()[0]
    ds = dt.make_batches(rows, tok, device)
    selected = sample(ds, rows)
    net = joint.ShortJoint(lm, "T1C").to(device)
    check(sum(p.numel() for p in net.parameters()) == cfg["params"] and
          len(list(net.parameters())) == cfg["trainable_tensors"], "Parameter mismatch")
    summary = dict(run_id=run_id, source_run=source_run, arm="T1C", seed=seed, split="train",
                   lock_sha256=audit.LOCK_SHA, card=gpu, source_hashes=hashes, capture=snapshots,
                   provenance=info, microbatch_limit=LIMIT, sample=selected, steps={},
                   script_sha256={f: digest(HERE/f) for f in ("gradient_probe.py", "validation_report.py")})
    records = []
    dt.sync(device, reset=True)
    start = time.perf_counter()
    for snap in snapshots["checkpoints"]:
        step = snap["step"]
        path = src/"probes"/snap["file"]
        check(snap["tensors"] == len(net.state_dict()), "Incomplete snapshot")
        if step == 0:
            verify_state(net, path)
        else:
            dt.reload_model(net, path)
        if step == 801 and train["chosen"] == 3:
            verify_state(net, src/"best.pt")
        net.train()
        stats = defaultdict(list)
        for selection in selected:
            batch = selection["batch"]
            l1, l3, result = compare(net, ds, batch)
            print("step", step, "batch", batch, "global", result["global"], flush=True)
            for key, row in result.items():
                stats[key].append(row)
                records.append(dict(step=step, batch=batch, n=selection["n"], loss1=l1, loss3=l3, part=key, **row))
        verify_state(net, path)
        summary["steps"][str(step)] = {key: aggregate(items) for key,items in stats.items()}
    dt.sync(device)
    summary.update(seconds=time.perf_counter()-start, peak_gib=dt.peak(device), weights_unchanged=True)
    out.mkdir(parents=True, exist_ok=False)
    audit.csv_file(out/"gradients.csv", records)
    with (out/"report.md").open("x", encoding="utf8") as f:
        f.write(render(summary))
    summary["output_sha256"] = {f: digest(out/f) for f in ("gradients.csv", "report.md")}
    audit.ranks.write(out/"summary.json", summary)
    print(out/"report.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-run", default="u001")
    parser.add_argument("--seed", type=int, choices=(46,), default=46)
    run(**vars(parser.parse_args()))
