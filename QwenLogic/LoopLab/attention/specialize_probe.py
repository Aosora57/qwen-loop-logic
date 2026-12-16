"""S2 frozen K=3 trajectory, matched-input local Q/V ablations and BF16 diagnostics."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import specialize_train as st
from attention.specialize import Specialized, ARMS
from attention.rank_audit import read, require, sha, write, report
from attention_model import LOOP_LAYERS, autocast_ctx

K = 3
LAYERS = range(*LOOP_LAYERS)
COMPONENTS = ("q", "v", "attention", "ffn", "block")


def gram_stats(gram):
    norms = gram.diag().sqrt()
    denom = norms.outer(norms)
    return dict(frobenius=norms.tolist(),
                cosine=[[float(gram[i, j] / denom[i, j]) if denom[i, j] else None
                         for j in range(K)] for i in range(K)])


@torch.no_grad()
def matrices(net):
    """Concatenation over layers/projections adds their Frobenius Gram matrices."""
    stats, total = {}, torch.zeros((K, K), dtype=torch.float64)
    slots = [net.route(i, K)[0] for i in range(K)]
    for name in ("q", "v"):
        a, b = (getattr(net, f"adapter_{name}_{letter}").cpu().double() for letter in "AB")
        subtotal = torch.zeros_like(total)
        for i, idx in enumerate(LAYERS):
            delta = (b[i, slots] @ a[i, slots]).flatten(1) * net.spec["adapter_scale"]
            gram = delta @ delta.T
            stats[f"{idx}.{name}"] = gram_stats(gram)
            subtotal += gram
        stats[name] = gram_stats(subtotal)
        total += subtotal
    stats["all"] = gram_stats(total)
    return stats


def moments(original, corrected, valid, intended=None):
    """Aggregate sufficient statistics on valid coordinates, excluding right padding."""
    x = original.float()
    diff = corrected.float() - x
    def dot(u, v):
        return ((u * v).sum(-1) * valid).sum()
    def nonzero(u):
        return (u.count_nonzero(-1) * valid).sum()
    extra = [nonzero(intended), dot(intended, intended), dot(diff, intended)] if intended is not None else [x.new_zeros(())]*3
    return torch.stack([valid.sum().double() * x.shape[-1], nonzero(diff), dot(x, x), dot(diff, diff), *extra]).double()


def effect(totals, projection):
    n, changed, base2, diff2, intended, target2, cross = totals.tolist()
    require(n > 0 and np.isfinite(totals).all(), "Invalid activation statistics")
    result = dict(coordinates=int(n), changed=int(changed), changed_fraction=changed/n,
                  relative_l2=(diff2/base2)**.5 if base2 else None)
    if projection:
        result.update(intended_nonzero=int(intended), retained=changed/intended if intended else None,
                      actual_over_intended=(diff2/target2)**.5 if target2 else None,
                      actual_intended_cosine=cross/(target2*diff2)**.5 if diff2*target2 else None)
    return result


def local_pair(net, layer, i, step, h, pe, pos, valid):
    """Run exactly the same input twice. Only the adapted branch advances the trajectory."""
    captured = {}
    def observe(offset, name, original, delta, corrected):
        captured[name] = moments(original, corrected, valid, delta)
    def forward():
        return layer(h, attention_mask=None, position_embeddings=pe, position_ids=pos, use_cache=False)
    def capture_attn(_module, _args, output):
        captured["attention"] = output[0]
    def capture_mlp(_module, _args, output):
        captured["ffn"] = output
    with ExitStack() as stack:
        stack.callback(layer.self_attn.register_forward_hook(capture_attn).remove)
        stack.callback(layer.mlp.register_forward_hook(capture_mlp).remove)
        off = forward()
        baseline = captured.copy()
        for name in ("q", "v"):
            projection = getattr(layer.self_attn, name + "_proj")
            hook = net._correction(i, name, net.route(step, K))
            stack.callback(projection.register_forward_hook(hook, prepend=True).remove)
        stack.callback(setattr, net, "projection_observer", net.projection_observer)
        net.projection_observer = observe
        on = forward()
    for key in ("attention", "ffn"):
        captured[key] = moments(baseline[key], captured[key], valid)
    captured["block"] = moments(off, on, valid)
    return on, torch.stack([captured[name] for name in COMPONENTS])


@torch.no_grad()
def trajectory(net, ds):
    items, y, _ = ds
    device = y.device
    logits = torch.full((len(y), K + 1, 4), torch.nan, device=device)
    relative = torch.full((len(y), K), torch.nan, device=device)
    cosines = torch.full((len(y), K, K), torch.nan, device=device)
    totals = torch.zeros((K, len(LAYERS), len(COMPONENTS), 7), dtype=torch.float64, device=device)
    net.eval()
    with net.intervention("normal"), autocast_ctx(device):
        for x, positions, ix in items:
            ends = positions[:, -1]
            valid = torch.arange(x.shape[1], device=device)[None] <= ends[:, None]
            h, pe, pos = net.prefix(x)
            logits[ix, 0] = net.decode(h, ends, pe, pos)
            directions = []
            for step in range(K):
                q = h
                for i, idx in enumerate(LAYERS):
                    q, stats = local_pair(net, net.base.model.layers[idx], i, step, q, pe, pos, valid)
                    totals[step, i] += stats
                nxt = torch.lerp(h.float(), q.float(), 1.0/K).to(q.dtype)
                with torch.autocast(device.type, enabled=False):
                    delta = ((nxt.float() - h.float()) * valid[..., None]).flatten(1)
                    norm = delta.norm(dim=1)
                    relative[ix, step] = norm / (h.float()*valid[..., None]).flatten(1).norm(dim=1).clamp_min(1e-30)
                    directions.append(delta / norm[:, None].clamp_min(1e-30))
                    for j, previous in enumerate(directions):
                        cosines[ix, j, step] = cosines[ix, step, j] = (previous * directions[-1]).sum(1)
                h = nxt
                logits[ix, step + 1] = net.decode(h, ends, pe, pos)
    gold_p = logits.double().softmax(-1).gather(2, y[:, None, None].expand(-1, K+1, 1)).squeeze(-1)
    values = dict(logits=logits, relative_update=relative, update_cosine=cosines, gold_probability=gold_p,
                  probability_delta=gold_p[:, 1:] - gold_p[:, :-1])
    require(all(torch.isfinite(v).all() for v in values.values()), "Nonfinite trajectory values")
    return {k: v.cpu().numpy() for k,v in values.items()}, totals.cpu().numpy()


def summarize(values, totals):
    layers, rounds = [], []
    for s, data in enumerate(totals):
        def metrics(t):
            return {name: effect(t[i], i < 2) for i,name in enumerate(COMPONENTS)}
        layers.append({str(idx): metrics(data[i]) for i,idx in enumerate(LAYERS)})
        change = values["probability_delta"][:, s]
        rounds.append(dict(step=s+1, **metrics(data.sum(0)),
                           relative_update=float(values["relative_update"][:, s].mean()),
                           gold_probability=float(values["gold_probability"][:, s+1].mean()),
                           mean_probability_delta=float(change.mean()), improved=int((change > 0).sum())))
    return dict(layers=layers, rounds=rounds, update_cosine=values["update_cosine"].mean(0).tolist(),
                prefix_gold_probability=float(values["gold_probability"][:, 0].mean()))


def markdown(summary):
    def num(x):
        return "—" if x is None else f"{x:.7g}"
    def cos(m):
        return " / ".join(num(m[i][j]) for i,j in ((0,1),(0,2),(1,2)))
    rows = [f"# S2 轮次诊断 · {summary['arm']} · 种子 {summary['seed']}", "",
            f"开发集 {summary['n']} 题，选中第 {summary['chosen']} 轮训练权重，K3 终点与独立重载分数逐值相同。"
            "全程固定 K=3 和阻尼 1/3。每步用相同的后九层及字母头读取；第一步不同于独立 K1。", "",
            "## 有效修正矩阵 ΔW = BA", "",
            "按矩阵元素计算 Frobenius 范数和方向余弦。汇总时按层与投影拼接，层号从 0 开始。", "",
            "|投影|轮次 1 / 2 / 3 范数|方向余弦 1–2 / 1–3 / 2–3|", "|---|---|---|"]
    for key, stat in summary["matrices"].items():
        rows.append(f"|{key}|{' / '.join(map(num, stat['frobenius']))}|{cos(stat['cosine'])}|")
    rows += ["", "## 同轨迹隐藏更新与局部干预", "",
             f"更新方向余弦 1–2 / 1–3 / 2–3 为 {cos(summary['update_cosine'])}。"
             f"中间块入口读出的平均正解概率为 {num(summary['prefix_gold_probability'])}。", "",
             "|轮次|相对更新|正解概率|平均概率变化|上升题数|Q 留存|V 留存|注意力相对差|FFN 相对差|层输出相对差|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary["rounds"]:
        vals = [r["relative_update"], r["gold_probability"], r["mean_probability_delta"], r["improved"],
                r["q"]["retained"], r["v"]["retained"], *(r[k]["relative_l2"] for k in COMPONENTS[2:])]
        rows.append(f"|{r['step']}|" + "|".join(map(num, vals)) + "|")
    rows += ["", "仅统计有效 token。隐藏更新按题展平后计算范数比及方向余弦，再按题平均，零更新方向计 0。"
             "留存为 BF16 回写后实际变动元素数除以 FP32 非零增量元素数。各层固定输入，分别关闭、开启本层 Q/V，"
             "相对差取全体元素差的 L2 范数除以关闭时范数。FFN 差包含注意力变化的传递。"
             "仅开启分支进入下一层。各层细项见 summary.json。该诊断不能单独证明轮次分工或泛化收益。"]
    return "\n".join(rows) + "\n"


def inputs(args, device):
    dt = st.dt
    spec = ARMS[args.arm]
    folder = dt.tr.run_dir(args.source_run, args.arm, args.seed)
    cfg, train, ev = [read(folder / name) for name in ("config.json", "train.json", "eval_dev.json")]
    info = st.provenance(device, spec)
    dt._check_provenance(cfg, info)
    require(dt._evaluation_path(cfg, folder) == "P0" and cfg["arm_spec"] == spec
            and cfg["selection_budget"] == train["selection_k"] == K and train["updates"] == 801,
            "Not a completed S1 run")
    for rec in (cfg, train, ev):
        require((rec["run_id"], rec["arm"], rec["seed"]) == (args.source_run, args.arm, args.seed)
                and rec["params"] == st.BASE_PARAMS + st.EXTRA_PARAMS and rec["deterministic"] is True,
                "Source metadata mismatch")
    hashes = {name: sha(folder/name) for name in ("config.json", "train.json", "best.pt", "eval_dev.json",
                                                  "dev.npz", "interventions.npz")}
    hashes["eval_index.csv"] = sha(report.INDEX)
    for key, name in (("config", "config.json"), ("checkpoint", "best.pt"), ("train", "train.json"),
                      ("dev", "dev.npz"), ("interventions", "interventions.npz"), ("eval_index", "eval_index.csv")):
        require(ev[key + "_sha256"] == hashes[name], f"Hash mismatch: {name}")
    require(ev["split"] == "dev" and ev["n"] == 1562 and ev["repeat_exact"] is True
            and ev["budgets"] == cfg["budgets"] == spec["budgets"]
            and all(ev[k] == cfg[k] for k in ("source_sha256", "model_sha256", "precision")), "Dev mismatch")
    rows = dt.tr.load_chinese_splits()[1]
    index = dt.check_dev(rows)
    with np.load(folder/"dev.npz", allow_pickle=False) as archive:
        ids, gold, logits = [archive[key] for key in ("ids", "gold", "logits")]
    report.validate_score_arrays(ids, gold, logits, index, spec["budgets"])
    with np.load(folder/"interventions.npz", allow_pickle=False) as interventions:
        require(np.array_equal(ids, interventions["ids"]) and np.array_equal(gold, interventions["gold"])
                and np.array_equal(logits[:, K-1], interventions["repeat"]), "K3 repeat mismatch")
    return folder, rows, ids, gold, logits[:, K-1], hashes, info, train["chosen"], ev["slot_correction_norm"]


def run(args):
    require(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", n) for n in (args.source_run, args.run_id))
            and args.run_id not in (args.source_run, "reference") and 0 <= args.seed < 2**32, "Invalid run")
    dt = st.dt
    out = dt.tr.run_dir(args.run_id, args.arm, args.seed)
    require(out.resolve() == out and not out.exists(), "Refusing to overwrite existing probe")
    require(getattr(st.gpu_policy.select, "active", False), "Use run_on_card.py")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = dt.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one physical GPU")
    folder, rows, ids, gold, ref, hashes, info, chosen, norms = inputs(args, device)
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = dt.reload_model(Specialized(lm, args.arm).to(device), folder/"best.pt").requires_grad_(False)
    matrix = matrices(net)
    active = [norms[net.route(i, K)[0]] for i in range(K)]
    require(np.allclose(active, matrix["all"]["frobenius"], rtol=5e-6, atol=1e-10), "ΔW norm mismatch")
    values, totals = trajectory(net, dt.make_batches(rows, tok, device))
    require(np.array_equal(values["logits"][:, K], ref), "Trajectory did not reproduce independent K3 exactly")
    summary = dict(**vars(args), n=len(ids), split="dev", k=K, chosen=chosen, k3_exact=True,
                   source_sha256=hashes, script_sha256=sha(Path(__file__)), provenance=info,
                   matrices=matrix, **summarize(values, totals))
    out.mkdir(parents=True, exist_ok=False)
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids, gold=gold, **values, totals=totals,
                            components=np.array(COMPONENTS), layers=np.array(list(LAYERS)),
                            columns=np.array(["n", "changed", "base_sq", "change_sq", "intended_nonzero",
                                              "intended_sq", "change_dot_intended"]))
    summary["scores_sha256"] = sha(out/"scores.npz")
    write(out/"summary.json", summary)
    (out/"report.md").write_text(markdown(summary), encoding="utf8")
    print(out/"report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
