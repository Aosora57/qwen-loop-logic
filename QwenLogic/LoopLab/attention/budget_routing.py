"""U5. A single grouped out-of-fold quota diagnostic, limited to T1C dev."""
import argparse
import os
from pathlib import Path
import re
import sys
import time

if __name__ == "__main__":
    if "--time" not in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from attention import short_joint
import validation_report as audit
from frozen_calibration import split_groups
from verify_decision import ROOT, REPO, INDEX, check, match, read, digest, intervals

dt = short_joint.dt
rank = audit.ranks
SEEDS = (42, 43, 44, 45, 46)
REF = ROOT/"u001/reports/dev42-46/summary.json"
REF_HASH = "7f9a5766c3bb261718e8dc3c7efeec7688b37327bc3e454fd4f2cfd57ca74274"
METHODS = ("K1", "K2", "K3", "ridge")
CONTROLS = ("gap", "random")
FOLDS = 5
LIMIT = 9500
N = 1562


def features(z, lengths):
    x = np.asarray(z, dtype=np.float64)
    check(x.shape == (len(lengths), 4) and np.isfinite(x).all(), "Bad K1 logits")
    logp = x-x.max(1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(1, keepdims=True))
    p = np.exp(logp)
    top = np.sort(x, axis=1)
    return np.column_stack([p.max(1), -(p*logp).sum(1), top[:, -1]-top[:, -2], lengths])


def quotas(fold):
    """Allocate floor(N/10) slots without cross-fold score comparisons."""
    sizes = np.bincount(fold, minlength=FOLDS)
    check(len(sizes) == FOLDS and sizes.min() > 0, "Incomplete folds")
    units = sizes*(len(fold)//10)
    q, rem = np.divmod(units, len(fold))
    q[np.argsort(-rem, kind="stable")[:len(fold)//10-q.sum()]] += 1
    return q


def select(scores, fold):
    check(scores.shape == fold.shape and np.isfinite(scores).all(), "Invalid routing scores")
    take = np.zeros(len(fold), bool)
    for f, count in enumerate(quotas(fold)):
        ix = np.flatnonzero(fold == f)
        take[ix[np.argsort(-scores[ix], kind="stable")[:count]]] = True
    return take


def fit(x, target, fold):
    params = []
    for f in range(FOLDS):
        train = fold != f
        a, y = x[train], target[train].astype(float)
        mu, scale = a.mean(0), a.std(0)
        scale[scale < 1e-12] = 1.
        a = (a-mu)/scale
        beta = np.linalg.solve(a.T@a + np.eye(a.shape[1]), a.T@(y-y.mean()))
        params.append(np.r_[mu, scale, beta, y.mean()])
    return np.stack(params)


def score(x, fold, params):
    result = np.empty(len(x))
    for f in range(FOLDS):
        mu, scale, beta = np.split(params[f, :-1], 3)
        result[fold == f] = (((x[fold == f]-mu)/scale)*beta).sum(1)+params[f, -1]
    return result


def route(z, y, lengths, fold, seed):
    x = features(z[:, 0], lengths)
    hits = z.argmax(2) == y[:, None]
    params = fit(x, hits[:, 2].astype(int)-hits[:, 0], fold)
    predictions = score(x, fold, params)
    return dict(params=params, score=predictions, ridge=select(predictions, fold), gap=select(-x[:, 2], fold),
                random=select(np.random.default_rng([62194, seed]).random(len(y)), fold))


def pack(lengths, idx):
    """Replicate the original stable length sort and 9,500 padded-token cap."""
    batches = []
    for i in idx[np.argsort(lengths[idx], kind="stable")]:
        if not batches or (len(batches[-1])+1)*lengths[i] > LIMIT:
            batches.append([])
        batches[-1].append(i)
    return [(np.asarray(ids), int(lengths[ids[-1]])) for ids in batches]


def reference():
    check(digest(REF) == REF_HASH, "Changed U0 source")
    meta = read(REF)
    match(meta, split="dev", seeds=list(SEEDS), n=N, stems=1546, lock_sha256=audit.LOCK_SHA,
          index_sha256=digest(INDEX), old_only=False)
    return meta


def source(meta, seed):
    rec = meta["resources"]["T1C"][SEEDS.index(seed)]
    run = "t101" if seed <= 44 else "u001"
    match(rec, run_id=run, arm="T1C", seed=seed, exact_k1=True)
    return ROOT/run/"T1C"/f"s{seed}", rec


def dev(meta):
    index = rank.report.index_rows("dev")
    ids = np.asarray([r["example_id"] for r in index])
    y = np.asarray([r["answer"] for r in index])
    groups = np.asarray([r["stem_group"] for r in index])
    check(len(index) == len(set(ids)) == N and len(set(groups)) == 1546, "Dev index")
    logits = []
    for seed in SEEDS:
        path, rec = source(meta, seed)
        check(digest(path/"dev.npz") == rec["sha256"]["dev.npz"], "Changed dev logits")
        with np.load(path/"dev.npz", allow_pickle=False) as f:
            z = f["logits"]
            check(np.array_equal(f["ids"], ids) and np.array_equal(f["gold"], y) and
                  z.shape == (N,3,4) and z.dtype == np.float32 and np.isfinite(z).all(), "Dev alignment")
            logits.append(z)
    return index, ids, y, groups, np.stack(logits)


def encode(index, meta):
    import extract
    for name, sha in meta["validation"]["model"].items():
        if name.endswith(".json") or name == "merges.txt":
            check(digest(dt.tr.MODEL_DIR/name) == sha, "Tokenizer digest")
    expected = next(x["expected_sha256"] for x in meta["validation"]["manifest"]["files"]
                    if x["file"] == "dev_zh.txt")
    check(digest(audit.features.corpus.DATA/"dev_zh.txt") == expected, "Changed dev file")
    rows = audit.features.aligned_rows(index)
    tok = extract.AutoTokenizer.from_pretrained(str(dt.tr.MODEL_DIR), local_files_only=True)
    items = extract.prepare(rows, tok)
    pos = np.array([p for _,p in items])
    lengths = pos[:, -1]+1
    tokens = np.zeros((len(index), lengths.max()), dtype=np.int64)
    for i,(seq, _) in enumerate(items):
        check(len(seq) == lengths[i], "Wrong prompt length")
        tokens[i, :len(seq)] = seq
    b = pack(lengths, np.arange(len(index)))
    check(len(b) == 36 and lengths.sum() == 323547 and sum(len(ix)*w for ix,w in b) == 328887,
          "Changed input packing")
    return tokens, pos


def hash_indices(ix):
    import hashlib
    return hashlib.sha256(np.asarray(ix, dtype="<i8").tobytes()).hexdigest()


def fold_audit(groups, fold):
    checks = []
    for f, count in enumerate(quotas(fold)):
        train, valid = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        check(not np.intersect1d(groups[train], groups[valid]).size, "Stem leakage")
        checks.append(dict(fold=f, quota=int(count), n=len(valid), stems=len(set(groups[valid])),
                           train_sha256=hash_indices(train), valid_sha256=hash_indices(valid)))
    return checks


def plans(logits, y, pos, fold):
    rows = [route(z, y, pos[:, -1]+1, fold, seed) for z,seed in zip(logits, SEEDS, strict=True)]
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def scripts():
    return {name:digest(HERE/name) for name in ("budget_routing.py", "frozen_calibration.py", "rank_audit.py",
                                                "validation_report.py", "verify_decision.py")}


def prepare(root):
    folder = root/"prepared"
    check(not folder.exists(), "Existing preparation")
    meta = reference()
    index, ids, y, groups, z = dev(meta)
    tokens, pos = encode(index, meta)
    fold = split_groups(groups)
    checks = fold_audit(groups, fold)
    data = plans(z, y, pos, fold)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder/"inputs.npz", tokens=tokens, pos=pos, ids=ids, fold=fold)
    np.savez(folder/"routes.npz", **data)
    hashes = {name:digest(folder/name) for name in ("inputs.npz", "routes.npz")}
    summary = dict(run_id=root.name, split="dev", seeds=list(SEEDS), reference_sha256=REF_HASH,
                   strategy="per-fold largest remainder, descending score then input order", n=N, quota=N//10,
                   features=["confidence", "entropy_nats", "logit_gap", "token_count"], alpha=1., fold_seed=62194,
                   folds=checks, fold_sha256=hash_indices(fold), output_sha256=hashes, scripts=scripts())
    rank.write(folder/"summary.json", summary)
    print(folder, "fold quotas", quotas(fold).tolist(), "summary", digest(folder/"summary.json"))


def prepared(root):
    folder = root/"prepared"
    summary = read(folder/"summary.json")
    match(summary, run_id=root.name, split="dev", seeds=list(SEEDS), n=N, quota=N//10, alpha=1.,
          scripts=scripts(), reference_sha256=REF_HASH)
    for name in ("inputs.npz", "routes.npz"):
        check(digest(folder/name) == summary["output_sha256"][name], "Changed routing artifacts")
    with np.load(folder/"inputs.npz", allow_pickle=False) as f:
        check(set(f.files) == {"tokens", "pos", "ids", "fold"}, "Unexpected inputs")
        inputs = dict(f)
    with np.load(folder/"routes.npz", allow_pickle=False) as f:
        check(set(f.files) == {"params","score","ridge","gap","random"}, "Unexpected routing fields")
        data = dict(f)
    match(summary, fold_sha256=hash_indices(inputs["fold"]))
    return summary, inputs, data


def batches(x, pos, plan):
    for indices, width in plan:
        ix = torch.as_tensor(indices, device=x.device)
        yield x[ix, :width].contiguous(), pos[ix], ix


@torch.no_grad()
def execute(net, x, pos, full, method, fold, params):
    logits = torch.empty(len(x), 4, device=x.device, dtype=torch.float32)
    with dt.autocast_ctx(x.device):
        k = 1 if method == "ridge" else int(method[-1])
        for tokens, ends, ix in full:
            logits[ix] = net(tokens, ends, k).float()
        if method != "ridge":
            return logits, None
        lengths = pos[:, -1].cpu().numpy()+1
        x1 = features(logits.cpu().numpy(), lengths)
        take = select(score(x1, fold, params), fold)
        subset = pack(lengths, np.flatnonzero(take))
        for tokens, ends, ix in batches(x, pos, subset):
            logits[ix] = net(tokens, ends, 3).float()
        return logits, take


def cost(method, lengths, take=None):
    full = pack(lengths, np.arange(len(lengths)))
    depth = 28 if method == "ridge" else 28+4*(int(method[-1])-1)
    extra = pack(lengths, np.flatnonzero(take)) if take is not None else []
    return dict(batches=len(full)+len(extra), mean_depth=depth+36*sum(len(ix) for ix,_ in extra)/len(lengths),
                padded_layer_tokens=depth*sum(len(ix)*w for ix,w in full)+36*sum(len(ix)*w for ix,w in extra),
                valid_layer_tokens=int(depth*lengths.sum()+(36*lengths[take].sum() if extra else 0)))


def replay_diff(z, expected, take):
    check(z.shape == expected.shape and np.isfinite(z).all(), "Invalid replay")
    changed = np.any(z != expected, axis=1)
    check(not changed[~take].any(), "Unexpected full-batch difference")
    flipped = z.argmax(1) != expected.argmax(1)
    return dict(logit_rows=int(changed.sum()), max_abs=float(np.abs(z-expected).max()),
                changed_answers=int(flipped.sum()), rows=np.flatnonzero(flipped).tolist())


def measure(net, device, inputs, params, expected_mask):
    x, pos = (torch.as_tensor(inputs[k], device=device) for k in ("tokens","pos"))
    lengths = inputs["pos"][:, -1]+1
    full = list(batches(x, pos, pack(lengths, np.arange(len(x)))))
    results = {key: [] for key in METHODS}
    reference_z = {}
    # One full warmup per method, then a balanced order for timing positions.
    for r in range(-1, len(METHODS)):
        for method in METHODS[r:] + METHODS[:r]:
            dt.sync(device, reset=True)
            start = time.perf_counter()
            scores, mask = execute(net, x, pos, full, method, inputs["fold"], params)
            dt.sync(device)
            seconds = time.perf_counter()-start
            peak = dt.peak(device)
            z = scores.cpu().numpy()
            del scores
            if method == "ridge":
                check(np.array_equal(mask, expected_mask), "Recomputed mask differs")
            check(np.isfinite(z).all(), "Nonfinite replay")
            if r == -1:
                reference_z[method] = z
            else:
                check(np.array_equal(z, reference_z[method]), "Unstable repeat")
                results[method].append(dict(repeat=r+1, seconds=seconds, peak_gib=peak))
    return results, reference_z


def timing(root, seed):
    from attention.preservation_timing import card
    check(seed == 42, "Only the preregistered seed 42 is timed")
    folder = root/"timing"/f"s{seed}"
    check(not folder.exists(), "Timing already exists")
    gpu = card()
    check(audit.joint.CARDS[gpu["uuid"]] == gpu["physical_index"] in (3,4), "Unexpected GPU")
    _, inputs, data = prepared(root)
    meta = reference()
    path, rec = source(meta, seed)
    for name in ("best.pt", "config.json"):
        check(digest(path/name) == rec["sha256"][name], "Checkpoint or config changed")
    cfg = read(path/"config.json")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    device = dt.select_device()
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "Need one explicit GPU")
    env = dt.tr.env_info(device, dt.tr.MODEL_DIR)
    match(env, visible_devices_env=gpu["uuid"])
    files = audit.dr.sources(None)
    for name in ("transfer_train.py", "short_joint.py"):
        files[str((HERE/name).relative_to(REPO))] = digest(HERE/name)
    precision = dict(dt.tr.precision_info(device,"P0"), deterministic=torch.are_deterministic_algorithms_enabled(),
                     cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"], readout="float32")
    match(cfg, precision=precision, source_sha256=files, model_sha256=dt.tr.model_hashes(dt.tr.MODEL_DIR))
    check(rank.report._environment(env) == meta["protocol"]["environment"], "Environment changed")
    _, lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR, device)
    net = dt.reload_model(short_joint.ShortJoint(lm,"T1C").to(device), path/"best.pt").requires_grad_(False)
    samples, z = measure(net, device, inputs, data["params"][0], data["ridge"][0])
    check(digest(path/"dev.npz") == rec["sha256"]["dev.npz"], "Changed reference")
    with np.load(path/"dev.npz", allow_pickle=False) as f:
        check(np.array_equal(f["ids"], inputs["ids"]), "Changed reference order")
        archived = f["logits"]
    diff = verify_replay(z, archived, data["ridge"][0])
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder/"logits.npz", **z)
    rank.write(folder/"summary.json", dict(run_id=root.name, seed=seed, card=gpu, environment=env, samples=samples,
               split="dev", warmups=1, repeats=len(METHODS), methods=list(METHODS), diff=diff,
               prepared_sha256=digest(root/"prepared/summary.json"), logits_sha256=digest(folder/"logits.npz")))
    print(folder, diff, flush=True)


def verify_replay(z, archived, take):
    for i,k in enumerate(METHODS[:3]):
        check(np.array_equal(z[k], archived[:,i]), f"Full {k} differs")
    return replay_diff(z["ridge"], np.where(take[:,None], archived[:,2], archived[:,0]), take)


def analyze(z, y, groups, inputs, data):
    fold = inputs["fold"]
    lengths = inputs["pos"][:, -1]+1
    scores, costs, oracle = {}, {}, {}
    for j,seed in enumerate(SEEDS):
        predictions = {k: z[j,:,i] for i,k in enumerate(METHODS[:3])}
        costs[seed] = {k: cost(k, lengths) for k in predictions}
        for key in ("ridge", *CONTROLS):
            take = data[key][j]
            predictions[key] = np.where(take[:,None], predictions["K3"], predictions["K1"])
            costs[seed][key] = cost("ridge", lengths, take)
        scores[seed] = {k:rank.rank_scores(p,y) for k,p in predictions.items()}
        a, b = (scores[seed][k]["rank"] == 1 for k in ("K1","K3"))
        net = b.astype(int)-a
        expected, best = 0., 0
        for f, q in enumerate(quotas(fold)):
            v = net[fold == f]
            expected += float(v.mean()*q)
            best += int(np.sort(-v)[:q].sum()*-1)
        oracle[seed] = dict(union=int((a|b).sum()), quota_bound=int(a.sum())+best,
                            random_expected_net=expected, fixed=int((~a&b).sum()), spoiled=int((a&~b).sum()))
    metrics = {}
    for label in (*SEEDS, "all"):
        keys = SEEDS if label == "all" else [label]
        s = {k:rank.stack([scores[j][k] for j in keys]) for k in scores[42]}
        metrics[label] = {k:dict(correct=int((v["rank"]==1).sum()), **rank.metrics(v),
                                 vs_k1=rank.transitions(s["K1"], v)) for k,v in s.items()}
    paired = {key:audit.base.paired(s[key],s["ridge"],groups) for key in s if key != "ridge"}
    return dict(metrics=metrics, oracle=oracle, costs=costs, paired=paired), scores


def measured(root, archived, mask, y, meta):
    folder = root/"timing/s42"
    rec = read(folder/"summary.json")
    match(rec, run_id=root.name, seed=42, split="dev", warmups=1, repeats=len(METHODS), methods=list(METHODS),
          prepared_sha256=digest(root/"prepared/summary.json"), logits_sha256=digest(folder/"logits.npz"))
    gpu = rec["card"]
    check(audit.joint.CARDS[gpu["uuid"]] == gpu["physical_index"] in (3,4), "Unexpected timing card")
    match(rec["environment"], visible_devices_env=gpu["uuid"])
    check(rank.report._environment(rec["environment"]) == meta["protocol"]["environment"], "Timing environment")
    with np.load(folder/"logits.npz", allow_pickle=False) as f:
        match(rec, diff=verify_replay(f, archived, mask))
        m = rank.rank_scores(f["ridge"],y)
        rec["actual"] = dict(correct=int((m["rank"]==1).sum()), **rank.metrics(m))
    for key in METHODS:
        samples = rec["samples"][key]
        check([r["repeat"] for r in samples] == list(range(1,len(METHODS)+1)) and
              all(0 < r["seconds"] < np.inf and 0 < r["peak_gib"] < np.inf for r in samples), "Bad samples")
    return rec


def predictions(ids, groups, y, inputs, data, scores):
    for j,seed in enumerate(SEEDS):
        for i,id_ in enumerate(ids):
            yield dict(seed=seed, id=id_, group=groups[i], fold=inputs["fold"][i], gold="ABCD"[y[i]],
                       tokens=inputs["pos"][i,-1]+1, score=data["score"][j,i],
                       **{key+"_selected":int(data[key][j,i]) for key in ("ridge", *CONTROLS)},
                       **{key:"ABCD"[s["pred"][i]] for key,s in scores[seed].items()})


def render(s):
    lines = ["# U5 · 开发集固定配额诊断", "",
             "T1C 五个种子分别拟合。开发集已参与模型选轮，此分析也使用了开发集的其他折标签，"
             "不提供独立泛化证据。保持选项原序，所有预测按原题序回填。", "",
             "固定随机数 62194 打乱唯一题干，循环分五折。每折只在其余四折计算特征均值、总体标准差和回归系数。"
             "特征为 K1 最大概率、自然对数熵、最高与次高 logit 差、有效 token 数。"
             "目标为 K3 正确指示减 K1 正确指示。最小化残差平方和加系数平方和，截距免罚。", "",
             "每个种子固定选 156/1562 题，约 9.99%。按各折题数的最大余数法分配，余数同分先取较小折号。"
             "在折内取分数最高的题，避免其他折的预测影响本折阈值。同分先取原序靠前的题。"
             "gap 取分差最小的题，random 用 NumPy default_rng([62194, 种子]) 生成均匀分数，两者配额相同。", "",
             "## 归档分数重放", "",
             "所选题用已保存的独立 K3 预测替换 K1。合计按题次统计。改对错均相对 K1。", "",
             "|种子|方法|正确|准确率%|改对|改错|净增|换答|NLL|Brier|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for seed, results in s["metrics"].items():
        for k,r in results.items():
            p = r["vs_k1"]
            lines.append(f"|{seed}|{k}|{r['correct']}|{100*r['top1']:.3f}|{p['fixed']}|{p['spoiled']}|"
                         f"{p['fixed']-p['spoiled']:+d}|{p['changed']}|{r['nll']:.5f}|{r['brier']:.5f}|")
    lines.extend(["", "## 五种子 ridge 减对照", "",
                  "|对照|改对|改错|净增|百分点差|95%区间|", "|---|---|---|---|---|---|"])
    for k,p in s["paired"].items():
        lines.append(f"|{k}|{p['fixed']}|{p['spoiled']}|{p['net']:+d}|{p['delta_pp']:+.4f}|{p['ci95']}|")
    lines.extend(["", "固定折外预测，同题先平均种子差，再按题干组配对重抽 10,000 次（62194）。"
                  "区间不含重新拟合、配额变化和种子不确定性，未校正多重比较。", "",
                  "## 互补性", "", "并集与同配额最优需要知道真值，只作离线上界。随机期望按折内均匀抽取计算。", "",
                  "|种子|仅K3对|仅K1对|并集正确|同配额上界正确|随机预期净增|","|---|---|---|---|---|---|"])
    for seed,r in s["oracle"].items():
        lines.append(f"|{seed}|{r['fixed']}|{r['spoiled']}|{r['union']}|{r['quota_bound']}|{r['random_expected_net']:+.3f}|")
    lines.extend(["", "## 计算成本", "",
                  "路由完整运行 K1 后，选中题重新从输入运行 K3，按长度重组到每批上限 9,500 个填充 token。"
                  "选中题共调用 64 层。下表为五种子均值，层 token 无法体现短批与主机传输开销。", "",
                  "|方法|层/题|批数|有效层 token|填充后层 token|","|---|---|---|---|---|"])
    for k in s["metrics"]["all"]:
        values = [np.mean([row[k][field] for row in s["costs"].values()])
                  for field in ("mean_depth","batches","valid_layer_tokens","padded_layer_tokens")]
        lines.append("|"+k+"|"+"|".join(f"{v:.3f}" for v in values)+"|")
    t = s["timing"]
    d, a = t["diff"], t["actual"]
    lines.extend(["", f"种子 42，物理卡 {t['card']['physical_index']}。每法全量预热一次，随后四轮按 K1、K2、K3、ridge "
                  "循环移位平衡位置。输入已分词并驻留设备，计时含完整前向、路由特征、CPU 打分排序、"
                  "数据传输、K3 重组与重算、结果拼接和结束同步。排除加载、拟合、预热及计时后核验。", "",
                  "|方法|逐次毫秒/题|平均毫秒/题|峰值GiB|","|---|---|---|---|"])
    for k,samples in t["samples"].items():
        ms = [1000*r["seconds"]/N for r in samples]
        lines.append(f"|{k}|"+ "、".join(f"{x:.4f}" for x in ms) +
                     f"|{np.mean(ms):.4f}|{max(r['peak_gib'] for r in samples):.3f}|")
    lines.extend(["", "所有固定预算逐值复现，所有轮次重算的路由掩码均与 CPU 一致。"
                  f"重组后 {d['logit_rows']} 题分数变化，最大绝对差 {d['max_abs']:.6g}，换答 {d['changed_answers']} 题。"
                  f"实测路由正确 {a['correct']} 题，NLL {a['nll']:.5f}，Brier {a['brier']:.5f}。", ""])
    return "\n".join(lines)


def report(root):
    folder = root/"reports/dev42-46"
    check(not folder.exists(), "Report already exists")
    meta = reference()
    summary, inputs, data = prepared(root)
    index, ids, y, groups, z = dev(meta)
    fold = split_groups(groups)
    tokens, pos = encode(index, meta)
    match(summary, folds=fold_audit(groups, fold))
    for key,v in dict(tokens=tokens,pos=pos,ids=ids,fold=fold).items():
        check(np.array_equal(v, inputs[key]), "Prepared inputs changed")
    for k,values in plans(z,y,pos,fold).items():
        check(np.allclose(data[k],values,rtol=0,atol=1e-12) if k in ("params","score")
              else np.array_equal(data[k],values), "Prepared plans changed")
    timing_data = measured(root, z[0], data["ridge"][0], y, meta)
    result, scores = analyze(z, y, groups, inputs, data)
    result.update(prepared=summary, timing=timing_data, timing_sha256=digest(root/"timing/s42/summary.json"))
    folder.mkdir(parents=True, exist_ok=False)
    audit.csv_file(folder/"predictions.csv", predictions(ids,groups,y,inputs,data,scores))
    with (folder/"report.md").open("x", encoding="utf8") as fp:
        fp.write(render(result))
    result["output_sha256"] = {name:digest(folder/name) for name in ("predictions.csv","report.md")}
    rank.write(folder/"summary.json", result)
    print(folder/"report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("prepare","time","report"):
        mode.add_argument("--"+option, action="store_true")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, choices=[42], default=42)
    args = parser.parse_args()
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",args.run_id)
          and args.run_id not in ("u001","t101","reference"), "Invalid run")
    target = ROOT/args.run_id
    check(target.resolve() == target, "Symlinked run")
    if args.prepare:
        prepare(target)
    elif args.time:
        timing(target, args.seed)
    else:
        report(target)
