"""Read-only S3 dev probe. Both endpoints must exactly reproduce independent evaluation."""
import argparse
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from attention import decision_train as dt
from attention.verify_decision import check, match, read, digest
from attention.rank_audit import write, report
import corpus
import gpu_policy

ARMS = ("S3J", "S3C")
KS = (2, 4)
TIMES = ("half", "end")
METRICS = ("cosine_distance", "nmse", "kl_4_to_2", "kl_2_to_4")
GROUPS = {"both_right": "均对", "fixed": "错→对", "spoiled": "对→错", "both_wrong": "均错"}
SPEC = dict(dt.ARMS["E0"], joint_budgets=list(KS), selection_budget=4)


def source(run, seed, arm, rows, info):
    path = dt.tr.run_dir(run, arm, seed)
    check(path.resolve() == path, "Symlinked source directory")
    cfg, train, ev = [read(path/f) for f in ("config.json", "train.json", "eval_dev.json")]
    files = ("config.json", "train.json", "best.pt", "dev.npz", "eval_dev.json")
    hashes = {name: digest(path/name) for name in files}
    for obj in (cfg, train, ev):
        match(obj, run_id=run, seed=seed, arm=arm, deterministic=True, head="letter",
              params=596049920, new_params=0)
    match(cfg, **SPEC, arm_spec=SPEC, smoke=False, short=False, gate_path="P0", mode="causal")
    dt._check_provenance(cfg, info)
    hp = cfg["hyperparameters"]
    match(hp, aux_weight=.1, microbatch_token_budget=1800, budget_sampling="independent K2,K4; mean loss")
    match(train, updates=801, selection_k=4, gate_path="P0", smoke=False, short=False)
    for obj in (train, ev):
        match(obj, checkpoint_sha256=hashes["best.pt"], config_sha256=hashes["config.json"])
    match(ev, train_sha256=hashes["train.json"], dev_sha256=hashes["dev.npz"],
          model_sha256=info["model_sha256"], source_sha256=info["source_sha256"], precision=info["precision"],
          split="dev", n=len(rows), budgets=SPEC["budgets"], eval_index_sha256=digest(report.INDEX),
          validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=SPEC["budgets"]))
    check(report._environment(ev["environment"]) == report._environment(info["environment"])
          and ev["environment"]["visible_devices_env"] == info["environment"]["visible_devices_env"],
          "Use the same GPU and runtime as the independent dev evaluation")
    with np.load(path/"dev.npz", allow_pickle=False) as data:
        ids, gold, z = data["ids"], data["gold"], data["logits"]
    check(ids.shape == gold.shape == (len(rows),) and z.dtype == np.float32
          and gold.dtype.kind in "iu", "Invalid dev arrays")
    dt.validate_score_arrays(ids, gold, z, rows, SPEC["budgets"])
    history = train["history"]
    check(len(history) == 3, "Incomplete training")
    best = max(range(3), key=lambda j: (history[j]["dev"]["correct"], -history[j]["dev"]["nll"]))
    match(train, chosen=best+1)
    match(history[best]["dev"], correct=int((z[:, 3].argmax(1) == gold).sum()))
    for row in history:
        match(row["aux"], active_fraction=int(arm == "S3C"))
    return path/"best.pt", z[:, [1, 3]], dict(sha256=hashes, chosen=best+1, hyperparameters=hp)


@torch.no_grad()
def trace(net, batches, expected):
    """No label input. Decode the midpoint separately from an unmodified trajectory."""
    n = len(expected)
    check(expected.shape == (n, 2, 4), "Expected archived K2 and K4")
    states = torch.empty(n, 2, 2, net.hidden_size)
    logits = torch.empty(n, 2, 2, 4)
    seen = np.concatenate([ix.cpu().numpy() for _, _, ix in batches])
    check(np.array_equal(np.sort(seen), np.arange(n)), "Missing or repeated dev rows")
    net.eval()
    for j, k in enumerate(KS):
        with dt.autocast_ctx(batches[0][0].device):
            for x, pos, ix in batches:
                ends = pos[:, -1]
                rows = torch.arange(len(x), device=x.device)
                u, pe, rope = net.prefix(x)
                idx = ix.cpu()
                for step in range(k):
                    u = net.loop_step(u, pe, rope, ends, step, k)
                    if step + 1 == k//2:
                        mid = u
                for t, h in enumerate((mid, u)):
                    states[idx, j, t] = h[rows, ends].float().cpu()
                    logits[idx, j, t] = net.decode(h, ends, pe, rope).float().cpu()
        check(np.array_equal(logits[:, j, 1].numpy(), expected[:, j]), f"K{k} replay mismatch")
    check(torch.isfinite(states).all() and torch.isfinite(logits).all(), "Nonfinite probe")
    return distances(states.double(), logits.double()) | {"logits": logits.numpy()}


def distances(states, logits):
    u, v = states.unbind(1)
    energy = v.square().sum(-1)
    check((energy > 0).all() and (u.square().sum(-1) > 0).all(), "Zero state norm")
    p, q = logits.log_softmax(-1).unbind(1)
    return dict(cosine_distance=(1 - torch.cosine_similarity(u, v, dim=-1)).numpy(),
                nmse=((u-v).square().sum(-1)/energy).numpy(),
                kl_4_to_2=(q.exp()*(q-p)).sum(-1).numpy(),
                kl_2_to_4=(p.exp()*(p-q)).sum(-1).numpy())


def bootstrap(values, groups):
    """Pool questions, resample whole stem groups, same draws for every paired difference."""
    d = np.column_stack(list(values.values())).astype(np.float64)
    check(len(d) == len(groups) > 0 and np.isfinite(d).all(), "Invalid paired data")
    idx = np.unique(groups, return_inverse=True)[1]
    sizes = np.bincount(idx)
    totals = np.zeros((len(sizes), d.shape[1]))
    np.add.at(totals, idx, d)
    rng = np.random.default_rng(62194)
    samples = []
    for _ in range(50):
        ids = rng.integers(len(sizes), size=(200, len(sizes)))
        samples.append(totals[ids].sum(1) / sizes[ids].sum(1)[:, None])
    intervals = np.quantile(np.concatenate(samples), [.025, .975], axis=0).T
    return {name: dict(delta=float(d[:, j].mean()), ci95=intervals[j].tolist())
            for j, name in enumerate(values)}


def analyze(data, gold, groups):
    stats, vectors = {}, {}
    for arm in ARMS:
        arrays = data[arm]
        shallow, deep = (arrays["logits"][:, :, 1].argmax(-1) == gold[:, None]).T
        masks = dict(both_right=shallow & deep, fixed=~shallow & deep,
                     spoiled=shallow & ~deep, both_wrong=~shallow & ~deep)
        v = {f"{m}_{time}": arrays[m][:, j] for m in METRICS for j, time in enumerate(TIMES)}
        v["cosine_distance_mean"] = arrays["cosine_distance"].mean(1)
        def means(mask):
            return dict(n=int(mask.sum()), **{k: float(x[mask].mean()) if mask.any() else None
                                              for k, x in v.items()})
        stats[arm] = {k: means(mask) for k, mask in masks.items()}
        v.update(k2_pct=100.*shallow, k4_pct=100.*deep, depth_gain_pp=100.*deep-100.*shallow)
        stats[arm]["all"] = means(np.ones(len(gold), dtype=bool))
        vectors[arm] = v
    deltas = {k: x-vectors["S3J"][k] for k, x in vectors["S3C"].items()}
    return stats, bootstrap(deltas, groups)


def render(meta):
    stats, diffs = meta["statistics"], meta["paired"]
    def result(key, smaller):
        low, high = diffs[key]["ci95"]
        if low <= 0 <= high:
            return "区间含零，方向未定"
        return "改善" if (high < 0) == smaller else "变差"
    lines = [f"# S3 决策末位对齐诊断 · {meta['source_run']} · 种子 {meta['seed']}", "",
             f"开发集 {meta['n']} 题、{meta['stems']} 个题干。两组 K2、K4 的末点 logits 均与独立评测逐值相同。",
             f"两时点平均余弦距离{result('cosine_distance_mean', True)}。"
             f"K2 准确率{result('k2_pct', False)}。K4 准确率{result('k4_pct', False)}。",
             "", "K2 第 1、2 步分别对照 K4 第 2、4 步。取阻尼更新后、后缀前的决策末位。"
             "NMSE 为差向量平方和除以 K4 向量平方和。中点和末点分别经过相同后缀，"
             "四选项分布以自然对数计算 KL，温度为 1。中点解码不反馈到轨迹。",
             "", "差值为 S3C 减 S3J。按题干配对重采样 10,000 次，种子 62194，按题加权。"
             "区间逐项计算，未校正多重比较，不含跨种子变异。表示靠近不代表正确率提升。",
             "", "|指标|S3J|S3C|差值|95% 区间|", "|---|---:|---:|---:|---:|"]
    for key, d in diffs.items():
        lo, hi = d["ci95"]
        lines.append(f"|{key}|{stats['S3J']['all'][key]:.7g}|{stats['S3C']['all'][key]:.7g}|"
                     f"{d['delta']:+.7g}|[{lo:+.7g}, {hi:+.7g}]|")
    lines += ["", "half 和 end 对应归一化时间 1/2 与 1。pct 为正确率百分数，depth_gain_pp 为 K4 减 K2 的百分点。",
              "", "## 按末点 K2 → K4 正误分组", "", "标签仅在前向结束后分组。两模型分组成员可能不同，组内均值只作描述。",
              "", "|组别|正误|题数|时间|余弦距离|NMSE|KL(4‖2)|KL(2‖4)|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for key, label in GROUPS.items():
            s = stats[arm][key]
            for time in TIMES:
                row = [f"{s[m+'_'+time]:.7g}" if s["n"] else "—" for m in METRICS]
                lines.append(f"|{arm}|{label}|{s['n']}|{time}|" + "|".join(row) + "|")
    return "\n".join(lines) + "\n"


def destination(args):
    for name in (args.run_id, args.source_run):
        check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name) and name != "reference",
              "Unsafe run ID")
    check(args.run_id != args.source_run and 0 <= args.seed < 2**32, "New run ID and valid seed required")
    out = dt.tr.run_dir(args.run_id, "S3J-S3C", args.seed)
    check(out.resolve() == out, "Output symlink")
    if out.exists():
        raise FileExistsError(out)
    return out


def run(args, device):
    out = destination(args)
    rows = dt.index_rows("dev")
    keep = {r["example_id"] for r in rows}
    check(len(keep) == len(rows) == 1562, "Incomplete dev index")
    dev = [r for r in corpus.raw("dev") if str(r["example_id"]) in keep]
    dt.check_dev(dev)
    info = dt.provenance(device, SPEC)
    train_path = HERE/"transfer_train.py"
    info["source_sha256"][str(train_path.relative_to(dt.tr.ROOT))] = digest(train_path)
    inputs = {arm: source(args.source_run, args.seed, arm, rows, info) for arm in ARMS}
    check(inputs["S3J"][2]["hyperparameters"] == inputs["S3C"][2]["hyperparameters"],
          "Mismatched training protocol")
    tok, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    batches, gold, _ = dt.make_batches(dev, tok, device)
    gold = gold.cpu().numpy()
    check(np.array_equal(gold, [r["answer"] for r in rows]), "Batch labels differ")
    groups = np.array([r["stem_group"] for r in rows])
    ids = np.array([r["example_id"] for r in rows])
    net = dt.Decision(lm, "E0").to(device).requires_grad_(False)
    data, resources = {}, {}
    for arm, (checkpoint, expected, resource) in inputs.items():
        dt.reload_model(net, checkpoint)
        data[arm] = trace(net, batches, expected)
        resources[arm] = dict(resource, exact_k2=True, exact_k4=True)
        print(arm, "K2/K4 verified", flush=True)
    stats, paired = analyze(data, gold, groups)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"probe.npz").open("xb") as fp:
        np.savez_compressed(fp, ids=ids, gold=gold, groups=groups, arms=np.array(ARMS), budgets=np.array(KS),
                            times=np.array([.5, 1.]), **{k: np.stack([data[a][k] for a in ARMS])
                                                      for k in (*METRICS, "logits")})
    meta = dict(**vars(args), split="dev", n=len(rows), stems=len(np.unique(groups)),
                sources=resources, precision=info["precision"], environment=info["environment"],
                model_sha256=info["model_sha256"], source_sha256=info["source_sha256"],
                eval_index_sha256=digest(report.INDEX), probe_sha256=digest(out/"probe.npz"),
                code_sha256={p.name: digest(p) for p in (Path(__file__), HERE/"verify_decision.py",
                                                         HERE/"rank_audit.py", HERE.parent/"attention_report.py")},
                axes=dict(logits=["arm", "id", "budget", "time", "choice"], distances=["arm", "id", "time"]),
                bootstrap=dict(unit="stem_group", draws=10000, seed=62194, contrast="S3C-S3J"),
                statistics=stats, paired=paired)
    write(out/"summary.json", meta)
    with (out/"report.md").open("x", encoding="utf8") as fp:
        fp.write(render(meta))
    print(out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--source-run", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    check(getattr(gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = dt.select_device()
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one GPU")
    run(args, device)


if __name__ == "__main__":
    main()
