"""Read-only dev audit, independent of the training and reporting modules.

CUDA_VISIBLE_DEVICES='' .venv/bin/python -B QwenLogic/LoopLab/attention/verify_decision.py --tag rank42
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO / ".local/attention"
INDEX = HERE.parent / "data/eval_index.csv"
# Physical card 2 on this host, recorded by run_on_card.py at evaluation.
GPU2 = "GPU-57628b1d-2e6d-4b9f-3854-00ae0a601ea8"
LETTERS = "ABCD"
HEADER = "split id seed arm K gold pred correct gold_rank".split()


def check(ok, name):
    if not ok:
        raise ValueError(name)


def match(data, **expected):
    for name, value in expected.items():
        check(name in data and data[name] == value, f"{name} mismatch")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score(z, gold):
    """No sorting or clipping. Break ties in favor of the lowest letter index."""
    z = np.asarray(z, dtype=np.float64)
    check(z.shape == (len(gold), 4) and np.isfinite(z).all(), "invalid logits")
    key = z[np.arange(len(gold)), gold]
    ahead = (z > key[:, None]) | ((z == key[:, None]) & (np.arange(4) < gold[:, None]))
    rank = 1 + ahead.sum(1)
    pred = z.argmax(1)
    shifted = z - z.max(1, keepdims=True)
    normalizer = np.logaddexp.reduce(shifted, axis=1)
    nll = normalizer - shifted[np.arange(len(gold)), gold]
    p = np.exp(shifted - normalizer[:, None])
    brier = (p*p).sum(1) + 1 - 2*np.exp(-nll)
    return dict(rank=rank, pred=pred, nll=float(nll.mean()), brier=float(brier.mean()))


def check_rows(reader, ids, y, seed, arm, k, item):
    for i, ident in enumerate(ids):
        row = next(reader, None)
        rank = item["rank"][i]
        expected = ["dev", ident, str(seed), arm, str(k), LETTERS[y[i]], LETTERS[item["pred"][i]],
                    "1" if rank == 1 else "0", str(rank)]
        check(row == expected, f"predictions.csv line {reader.line_num}, expected {expected}")


def intervals(net, groups):
    """Bootstrap signed counts and denominators jointly with the same stem draws."""
    _, idx, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    numerators = np.zeros(len(sizes), dtype=np.int64)
    np.add.at(numerators, idx, net.sum(axis=0))
    rng = np.random.default_rng(62194)
    samples = np.empty(10000)
    for i in range(0, samples.size, 125):
        draw = rng.choice(len(sizes), size=(125, len(sizes)), replace=True)
        samples[i:i+125] = (100 * numerators[draw].sum(1)) / (len(net) * sizes[draw].sum(1))
    bounds = np.percentile(samples, [1.25, 2.5, 97.5, 98.75]).round(4).tolist()
    return bounds[1:3], bounds[::3]


def compare(x, y, gold, groups):
    a, b = x == gold, y == gold
    net = a.astype(int) - b.astype(int)
    changed = x != y
    ci95, ci975 = intervals(net, groups)
    return dict(ci95=ci95, ci975=ci975, pp=round(float(net.mean()*100), 4),
                each=(net.mean(1)*100).round(4).tolist(), changed=int(changed.sum()),
                changed_each=changed.sum(1).tolist(), fixed=(net == 1).sum(1).tolist(),
                spoiled=(net == -1).sum(1).tolist(), unchanged_correct_by_seed=(a & b).sum(1).tolist(),
                unchanged_wrong_by_seed=(~a & ~b).sum(1).tolist(),
                answer_change_rate=round(float(changed.mean()*100), 4),
                answer_change_by_seed=(changed.mean(1)*100).round(4).tolist())


def strategy(arm):
    code = arm.removesuffix("L")
    head = {"R1A": "dot", "R1B": "cosine", "R1C": "residual", "R2C": "dot",
            "R2D": "dot", "R2CC": "cosine", "R2DC": "cosine"}.get(code, "letter")
    check(arm in ("B0", "E0", "R3B", "R2C", "R2CC", "R2D", "R2DC") or
          code in ("R1A", "R1B", "R1C", "R2A", "R2B", "R3A"), f"Unknown arm {arm}")
    tree = code if code in ("R2A", "R2B") else "R2C" if code.startswith("R2") else None
    loop = arm.endswith("L") or arm in ("E0", "R2D", "R2DC", "R3B")
    return dict(head=head, tree=tree, single=not loop, ranking_weight=.1 if code == "R3A" else 0.,
                joint_budgets=[1, 3] if arm == "R3B" else [], selection_budget=3 if loop else 1,
                budgets=[1, 2, 3, 4] if loop else [1])


def pairs(arms):
    chosen = {a: strategy(a)["selection_budget"] for a in arms}
    tree_controls = {"R2B": ("R2A",), "R2BL": ("R2AL",), "R2C": ("R1A", "R2B"),
                     "R2CC": ("R1B", "R2B"), "R2D": ("R1AL", "R2C", "R2BL"),
                     "R2DC": ("R1BL", "R2CC", "R2BL")}
    result = {}
    for arm, k in chosen.items():
        if k == 3:
            result[f"{arm}@K3 - {arm}@K1"] = ((arm, 3), (arm, 1))
        for other, j in chosen.items():
            if arm != other and (other == "B0" or (other == "E0" and k == 3) or arm == other + "L"
                                 or other in tree_controls.get(arm, ())):
                result[f"{arm}@K{k} - {other}@K{j}"] = ((arm, k), (other, j))
    return result


def validate_inputs(summary):
    model = {}
    for f in read(REPO / "QwenLogic/repo.json")["Data"]["Files"]:
        path = REPO / "QwenLogic/model" / f["Path"]
        model[f["Path"]] = digest(path)
        check(model[f["Path"]] == f["Sha256"] and path.stat().st_size == f["Size"], f["Path"])
    manifest = summary["validation"]["manifest"]
    match(summary["validation"], model=model)
    match(manifest, index="QwenLogic/data/source.json", eval_index_sha256=digest(INDEX))
    source = read(REPO / manifest["index"])["files"]
    for src, rec in zip(source, manifest["files"], strict=True):
        match(rec, file=src["file"], bytes=src["bytes"], ok=True,
              expected_sha256=src["sha256"], actual_sha256=src["sha256"])
        if rec["file"] in ("train_zh.txt", "dev_zh.txt"):
            check(digest(REPO / "QwenLogic/data" / rec["file"]) == src["sha256"], rec["file"])


def check_history(t, spec, seed, metric, n):
    rows = t["history"]
    check(len(rows) == 3, "Incomplete epochs")
    rng = random.Random(2026 + seed)
    best = None
    for i, row in enumerate(rows, 1):
        if spec["single"]:
            counts = [0, 267, 0, 0, 0]
        elif spec["joint_budgets"]:
            counts = [0, 267, 0, 267, 0]
        else:
            counts = np.bincount([rng.randint(1, 4) for _ in range(267)], minlength=5).tolist()
        d = row["dev"]
        match(d, n=n)
        check(0 <= d["correct"] <= n and abs(d["pct"] - 100*d["correct"]/n) < .0001 and
              0 <= d["nll"] < math.inf and 0 <= d["brier"] <= 2, "Invalid epoch score")
        order = (-d["correct"], d["nll"], i)
        selected = best is None or order < best
        match(row, epoch=i, budget_hist=counts, selected=selected)
        if selected:
            best = order
    match(t, chosen=best[-1], layer_tokens=sum(h["layer_tokens"] for h in rows),
          peak_gib=max(h["peak"] for h in rows))
    d = rows[best[-1]-1]["dev"]
    match(d, correct=int((metric["rank"] == 1).sum()))
    check(all(abs(metric[key] - d[key]) < 2.1e-6 for key in ("nll", "brier")), "Selected score mismatch")


def audit_cell(root, s, arm, seed, resource, ids, y, shared):
    folder = root / arm / f"s{seed}"
    c, t, ev = [read(folder / f) for f in ("config.json", "train.json", "eval_dev.json")]
    hashes = {name: digest(folder / name) for name in
              ("config.json", "train.json", "eval_dev.json", "dev.npz", "best.pt")}
    spec = strategy(arm)
    ks, k = spec["budgets"], spec["selection_budget"]
    protocol, facts = s["protocol"], s["validation"]
    precision, scale = protocol["precision"], protocol["micro_scale"]
    det = precision["deterministic"]
    check(0 < scale <= 1 and type(det) is bool, "Invalid settings")
    match(precision, gate_path="P0", base="bfloat16", master="float32", autocast="bfloat16",
          projection="bfloat16", multiply="bfloat16", readout="float32", local_tf32=None,
          delta_projection=None, matmul_tf32=False)
    if det:
        match(precision, cublas_workspace_config=":4096:8")
    env = protocol["environment"]
    match(env, device="cuda")
    match(env["gpu"], count=1)
    for d in (c, ev):
        match(d["environment"], **env, cuda_available=True)
        match(d, head=spec["head"], tree=spec["tree"], budgets=ks,
              precision=precision, model_sha256=facts["model"], source_sha256=c["source_sha256"])
    match(ev["environment"], visible_devices_env=GPU2)
    names = ["attention_train.py", "attention_model.py", "attention_masks.py", "common.py", "inner.py",
             "../RecurStudy/core.py", "../extract.py", "../corpus.py", "attention/decision.py",
             "attention/decision_train.py"]
    if spec["tree"]:
        names.append("attention/tree.py")
    match(c, source_sha256={str((HERE.parent / f).resolve().relative_to(REPO)): digest(HERE.parent / f)
                            for f in names}, arm_spec=spec, **spec, tied_embeddings=True)
    added = {"letter": 0, "dot": 524288, "cosine": 524289, "residual": 524289}[spec["head"]]
    for d in (c, t, ev, resource):
        match(d, arm=arm, seed=seed, run_id=root.name, deterministic=det, params=596049920+added, new_params=added)
    for d in (c, t):
        match(d, smoke=False, short=False, gate_path="P0", base_params=596049920)
    for d in (t, ev):
        match(d, config_sha256=hashes["config.json"], checkpoint_sha256=hashes["best.pt"])
    match(ev, split="dev", n=len(ids), device=t["device"], eval_index_sha256=facts["manifest"]["eval_index_sha256"],
          validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=ks))
    match(c["data"], train=12126, dev=len(ids), manifest=facts["manifest"])
    nt = c["data"]["train_tokens"]
    neutral = spec["tree"] == "R2C"
    check(nt == (shared.setdefault("neutral", nt) if neutral else 2492412), "Token count mismatch")
    match(t, selection_k=k, updates=801, train_tokens=nt, micro_scale=scale, head=spec["head"])
    check(t["device"] in ("cuda", "cuda:0"), "Unexpected device")
    sampling = {True: "uniform 1..4 for partition, execute K=1", False: "uniform 1..4 per batch"}[spec["single"]]
    if spec["joint_budgets"]:
        sampling = "independent K1,K3; mean loss"
    loss = "CE+0.5*Brier" + ("+0.1*softplus(max_wrong-gold)" if spec["ranking_weight"] else "")
    match(c["hyperparameters"], epochs=3, lr=1e-5, weight_decay=.02, warmup_frac=.06, grad_clip=1,
          optimizer="AdamW", optimizer_fused=True, schedule="cosine", dtype="bfloat16", loss=loss,
          micro_scale=scale, microbatch_token_budget=[0, 7600, 5400, 4200, 3500], budget_sampling=sampling)
    match(resource, sha256=hashes, eval_gpu=GPU2, source_sha256=c["source_sha256"], chosen=t["chosen"],
          train_tokens=nt, layer_tokens=t["layer_tokens"], hyperparameters=c["hyperparameters"],
          train_seconds=t["total_seconds"], train_peak_gib=t["peak_gib"], eval_peak_gib=ev["peak_gib"],
          latency=ev["latency"])
    check(set(ev["latency"]) == set(map(str, ks)), "Missing latency")
    for m in ev["latency"].values():
        check(m["batch_count"] == 36 and m["seconds"] > 0 and
              abs(m["seconds"]*1000/len(y) - m["ms_per_sample"]) < .0001, "Timing mismatch")
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        check(data["ids"].tolist() == ids and data["gold"].tolist() == y.tolist(), "Dev alignment mismatch")
        z = data["logits"]
    check(z.shape == (len(ids), len(ks), 4) and z.dtype == np.float32, "Bad logits shape/dtype")
    results = {b: score(z[:, i], y) for i, b in enumerate(ks)}
    check_history(t, spec, seed, results[k], len(ids))
    costs = tuple(r["layer_tokens"] for r in t["history"])
    check(costs == shared.setdefault((seed, neutral, k, arm == "R3B"), costs), "Paired layer token mismatch")
    return results, t["history"]


def verify(run_id, tag):
    check(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", x) for x in (run_id, tag)), "Invalid run or tag")
    root = ROOT / run_id
    folder = root / "reports" / tag
    s = read(folder / "summary.json")
    with INDEX.open(encoding="utf8", newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if r["split"] == "dev"]
    ids = [r["id"] for r in rows]
    gold = np.array([LETTERS.index(r["gold"]) for r in rows])
    groups = np.array([int(r["stem_group"]) for r in rows])
    check(len(set(ids)) == len(ids) == 1562, "Unexpected dev index")
    match(s, run_id=run_id, split="dev", n=len(ids), stems=len(set(groups)),
          report_sha256=digest(HERE / "decision_report.py"))
    arms, seeds = s["arms"], s["seeds"]
    check(len(arms) == len(set(arms)) > 0 and len(seeds) == len(set(seeds)) > 0 and
          all(type(x) is int and x >= 0 for x in seeds), "Invalid selection")
    check(set(s["metrics"]) == set(s["resources"]) == set(arms), "Unexpected arms")
    validate_inputs(s)
    predictions, stats, shared, epochs = {}, {}, {}, []
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp)
        check(next(reader, None) == HEADER, "CSV header mismatch")
        for arm in arms:
            budgets = strategy(arm)["budgets"]
            check(set(s["metrics"][arm]) == set(map(str, budgets)), f"{arm} budgets")
            items = []
            resources = s["resources"][arm]
            for seed, resource in zip(seeds, resources, strict=True):
                log = root / "logs" / f"d{arm}{seed}eval.gpu2.log"
                if log.exists():
                    with log.open(encoding="utf8") as stream:
                        check(stream.readline().strip() == f"Using physical GPU 2 ({GPU2})", str(log))
                try:
                    result, history = audit_cell(root, s, arm, seed, resource, ids, gold, shared)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{arm} s{seed} {exc}") from exc
                items.append(result)
                for h in history:
                    d = h["dev"]
                    epochs.append(f"{arm:6} {seed}  {h['epoch']}  {d['correct']:4d}  {d['pct']:7.4f}  "
                                  f"{d['nll']:.6f}  {d['brier']:.6f}  "
                                  f"{'*' if h['epoch'] == resource['chosen'] else ''}")
            for k in budgets:
                values = [item[k] for item in items]
                for seed, value in zip(seeds, values):
                    check_rows(reader, ids, gold, seed, arm, k, value)
                predictions[arm, k] = np.stack([v["pred"] for v in values])
                ranks = np.stack([v["rank"] for v in values])
                m = s["metrics"][arm][str(k)]
                match(m, n=len(rows), correct_each=(ranks == 1).sum(1).tolist())
                computed = dict(pct=100*(ranks == 1).mean(), top2_pct=100*(ranks <= 2).mean(),
                                nll=np.mean([v["nll"] for v in values]), brier=np.mean([v["brier"] for v in values]),
                                ms_per_sample=np.mean([r["latency"][str(k)]["ms_per_sample"] for r in resources]))
                for key, value in computed.items():
                    check(abs(m[key]-value) < 1e-10, f"{arm}@K{k} {key}")
                stats[arm, k] = computed
        check(next(reader, None) is None, "Surplus CSV rows")
        count = reader.line_num - 1
    comparisons = pairs(arms)
    check(set(comparisons) == set(s["paired"]), "Missing or unexpected contrasts")
    for label, (a, b) in comparisons.items():
        entry = s["paired"][label]
        try:
            match(entry, **compare(predictions[a], predictions[b], gold, groups))
            for key in ("nll", "brier", "top2_pct"):
                check(abs(entry["delta_" + key] - (stats[a][key] - stats[b][key])) < 1e-10, key)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{label} {exc}") from exc
    print(f"PASS {run_id}/{tag} | dev {len(rows)} | stems {len(set(groups))} | predictions {count} | "
          f"pairs {len(comparisons)} | bootstrap 10000 | GPU 2 {GPU2}")
    print("arm    seed ep right   acc%      NLL       Brier    * chosen")
    print(*epochs, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="decision01")
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    try:
        verify(args.run_id, args.tag)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"FAIL {exc}\n")
