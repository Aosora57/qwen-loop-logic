"""R0.3 cyclic option permutations on a frozen dev checkpoint.

From LoopLab via ../RecurStudy/run_on_card.py 2 attention/permutation.py
--source-run pilot01 --arm B0 --seed 42 --run-id perm01.
Use --preview alone for the CPU-only exclusion list. Metrics follow
https://arxiv.org/pdf/2611.31174 section 2 on the four specified orders.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank_audit import ROOT, read, report, require, sha, write

LETTERS = "ABCD"
ORDERS = np.stack([np.roll(np.arange(4), -i) for i in range(4)])
NAMES = ["".join(LETTERS[i] for i in p) for p in ORDERS]


def bodies(row):
    """Match extract.prompt's stripping at each *original* position."""
    require(len(row["options"]) == 4, "Expected four options")
    return [re.sub("^" + c + r"\s*[.．、:：)）]\s*", "", s.strip(), flags=re.I)
            for c, s in zip(LETTERS, row["options"])]


def rotated(row, order):
    options = bodies(row)
    # Re-add an outer marker so prepare strips exactly that marker, never a
    # leading letter that belongs to an option now occupying another position.
    return dict(row, options=[f"{c}. {options[i]}" for c, i in zip(LETTERS, order)],
                answer=list(order).index(row["answer"]))


def risks(row):
    """Conservative pre-inference rules, independent of predictions and gold."""
    options = [unicodedata.normalize("NFKC", s).strip() for s in bodies(row)]
    text = unicodedata.normalize("NFKC", row["text"] + "\n" + row["question"])
    normalized = [re.sub(r"\s+", "", s).rstrip("。.;；") for s in options]
    reasons = []
    if not all(normalized):
        reasons.append("空选项")
    if len(set(normalized)) < 4:
        reasons.append("重复选项")
    bare = [s if s == unicodedata.normalize("NFKC", raw.strip()) else ""
            for raw, s in zip(row["options"], options)]
    if any(re.search(r"^[A-D]\s*[.、:)·]|^[A-D],(?!\s*[A-Z])", s) for s in bare):
        reasons.append("模板处理后保留字母前缀")
    elif (not re.search("[A-D]", text) and len({s[:1] for s in bare}) > 1 and
          not all(re.match(r"[A-D]公司", s) for s in bare) and any(
            len(s) > 1 and s.startswith(c) and not s[1].isascii() for c, s in zip(LETTERS, bare))):
        reasons.append("疑似未分隔的原选项字母")
    elif not re.search("[A-D]", text) and any(re.match(c + r"\s+", s) for c, s in zip(LETTERS, options)):
        reasons.append("疑似空格分隔的原选项字母")
    if re.search(r"(?:选项|答案)\s*[A-D]|[A-D]\s*(?:选项|项)|第[一二三四1-4]个?(?:选项|答案)",
                 "\n".join([text, *options])):
        reasons.append("显式引用位置或字母")
    if any(re.search(r"(?:以上|上述|下列|以下)(?:任一|[各几三两四所均全都皆]|选项|答案)|前[两三二]项|其他选项|"
                     r"^(?:均不[是对]|都不[是对]|全[对错])|^[A-D][和、,与及][A-D](?:两项|都对|都错|均正确)", s)
           for s in options):
        reasons.append("跨选项引用")
    return reasons


def exclusions(rows):
    return {str(row["example_id"]): reasons for row in rows if (reasons := risks(row))}


def dev_rows():
    sys.path.insert(0, str(report.HERE.parent))
    import corpus
    index = report.index_rows("dev")
    ids = [row["example_id"] for row in index]
    keep = set(ids)
    rows = [r for r in corpus.raw("dev") if str(r["example_id"]) in keep]
    require(len(index) == len(keep) == 1562 and [str(r["example_id"]) for r in rows] == ids
            and [r["answer"] for r in rows] == [r["answer"] for r in index], "Dev mismatch")
    return rows


def analyze(logits, gold, keep):
    """[item, rotation, displayed position] → original content, no voting."""
    require(logits.shape == (len(gold), 4, 4) and np.isfinite(logits).all(), "Invalid scores")
    require(keep.dtype == bool and keep.shape == gold.shape and keep.any(), "Empty selection")
    positions = logits.argmax(2)
    answers = ORDERS[np.arange(4), positions]
    inverse = ORDERS.argsort(axis=1)
    content_logits = np.take_along_axis(logits, inverse[None], axis=2)
    gold_pos = inverse[:, gold].T
    selected = answers[keep]
    correct = selected == gold[keep, None]
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (gold_pos[keep], positions[keep]), 1)
    pairs = np.stack([selected[:, i] != selected[:, j] for i, j in combinations(range(4), 2)])
    def pct(x):
        return float(100 * x.mean())
    per_order = {}
    for j, name in enumerate(NAMES):
        per_order[name] = dict(accuracy_pct=pct(correct[:, j]),
                               flip_vs_abcd_pct=pct(selected[:, j] != selected[:, 0]),
                               position_counts=np.bincount(positions[keep, j], minlength=4).tolist())
    avg, all_correct = pct(correct), pct(correct.all(1))
    metrics = dict(n=int(keep.sum()), per_order=per_order, mean_accuracy_pct=avg,
                   worst_order_accuracy_pct=float(100 * correct.mean(0).min()), all_correct_pct=all_correct,
                   accuracy_drop_pp=avg-all_correct, retention=all_correct / avg if avg else None,
                   pairwise_flip_pct=pct(pairs), any_flip_pct=pct(pairs.any(0)),
                   mean_flip_vs_abcd_pct=pct(selected[:, 1:] != selected[:, :1]),
                   position_pct=(100 * confusion.sum(0) / confusion.sum()).tolist(),
                   accuracy_by_gold_position_pct=(100 * confusion.diagonal() / keep.sum()).tolist(),
                   gold_position_by_prediction=confusion.tolist(),
                   tied_max_count=int(((logits[keep] == logits[keep].max(2, keepdims=True)).sum(2) > 1).sum()))
    arrays = dict(orders=ORDERS, position_logits=logits, content_logits=content_logits,
                  predicted_position=positions, predicted_content=answers, gold_position=gold_pos, keep=keep)
    return metrics, arrays


def rotate_neutral(items, order):
    """Reorder whole pretokenized R2C branches, keeping batch composition and padding fixed."""
    import torch

    for tokens, pos, ix in items:
        lengths = pos[:, 2:6] - pos[:, 1:5]
        ends = pos.clone()
        ends[:, 2:6] = pos[:, 1:2] + lengths[:, order.tolist()].cumsum(1)
        columns = torch.arange(tokens.shape[1], device=tokens.device)[None]
        source = columns
        for dest, old in enumerate(order.tolist()):
            mask = (columns > ends[:, dest + 1:dest + 2]) & (columns <= ends[:, dest + 2:dest + 3])
            offset = pos[:, old + 1:old + 2] - ends[:, dest + 1:dest + 2]
            source = torch.where(mask, columns + offset, source)
        yield tokens.gather(1, source), ends, ix


def replay(net, rows, tok, device, k, reference, batcher, neutral=False):
    import torch
    from attention_model import autocast_ctx

    results = []
    with torch.no_grad():
        for name, order in zip(NAMES, ORDERS):
            if neutral and name != "ABCD":
                items = rotate_neutral(original, order)
            else:
                data = rows if name == "ABCD" else [rotated(row, order) for row in rows]
                items, y, _ = batcher(data, tok, device)
                require(y.tolist() == [r["answer"] for r in data], "Batch label mismatch")
                if neutral:
                    original = items
            z = torch.full((len(rows), 4), torch.nan, device=device)
            with autocast_ctx(device):
                for tokens, ends, ix in items:
                    z[ix] = net(tokens, ends, k).float()
            values = z.cpu().numpy()
            require(np.isfinite(values).all(), f"Nonfinite scores for {name}")
            if name == "ABCD":
                require(np.array_equal(values, reference), "Original scores differ from archived dev.npz")
            results.append(values)
            print(name, len(rows), "checked", flush=True)
    return np.stack(results, axis=1)


def decision_inputs(run, arm, seed, device):
    from attention import decision, decision_train as dt
    folder = dt.tr.run_dir(run, arm, seed)
    cfg, tr, ev = [read(folder / name) for name in ("config.json", "train.json", "eval_dev.json")]
    spec = decision.ARMS[arm]
    require(dt._evaluation_path(cfg, folder) == "P0" and cfg["arm_spec"] == spec and
            tr["updates"] == 801 and tr["selection_k"] == spec["selection_budget"], "Invalid training")
    for obj in (cfg, tr, ev):
        require((obj["run_id"], obj["arm"], obj["seed"]) == (run, arm, seed)
                and obj["params"] == cfg["params"] and obj["deterministic"] == cfg["deterministic"],
                "Decision metadata mismatch")
    dt._check_provenance(cfg, dt.provenance(device, spec))
    rows = dev_rows()
    index = dt.check_dev(rows)
    hashes = {name: sha(folder / name) for name in
              ("config.json", "train.json", "best.pt", "eval_dev.json", "dev.npz")}
    hashes["eval_index.csv"] = sha(report.INDEX)
    hashes["dev_zh.txt"] = sha(dt.tr.DATA_DIR / "dev_zh.txt")
    hashes["model"] = cfg["model_sha256"]
    require(ev["split"] == "dev" and ev["n"] == len(rows) and ev["budgets"] == spec["budgets"]
            and ev["checkpoint_sha256"] == hashes["best.pt"] and ev["config_sha256"] == hashes["config.json"]
            and ev["eval_index_sha256"] == hashes["eval_index.csv"]
            and all(ev[key] == cfg[key] for key in ("source_sha256", "model_sha256", "precision", "head", "tree")),
            "Decision evaluation mismatch")
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        ids, gold, z = data["ids"], data["gold"], data["logits"]
    report.validate_score_arrays(ids, gold, z, index, spec["budgets"])
    return folder, cfg, rows, hashes, dict(ids=ids, gold=gold, groups=np.array([r["stem_group"] for r in index])), z


def run(args):
    import os
    from functools import partial
    import torch
    import gpu_policy
    import attention_model as model
    import attention_train as train
    from attention import decision, decision_train as dt
    from trajectory import inputs

    require(getattr(gpu_policy.select, "active", False), "Use RecurStudy/run_on_card.py")
    require(all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in (args.run_id, args.source_run))
            and args.run_id not in ("reference", "pilot01", "gatepilot01", args.source_run)
            and args.arm in set(decision.ARMS) | {"E3", "E5", "E7"} and args.seed >= 0, "Invalid run")
    out = train.run_dir(args.run_id, args.arm, args.seed)
    require(out.resolve() == out and not out.exists(), f"Refusing to overwrite {out}")
    legacy = args.source_run in ("pilot01", "gatepilot01")
    if not legacy:
        cfg = read(train.run_dir(args.source_run, args.arm, args.seed) / "config.json")
        if cfg["deterministic"]:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = model.select_device()
    require(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA device")
    source = (args.source_run, args.arm, args.seed)
    folder, cfg, rows, hashes, arrays, z = inputs(*source) if legacy else decision_inputs(*source, device)
    k = cfg["selection_budget"]
    ref = z[:, cfg["budgets"].index(k)]
    excluded = exclusions(rows)
    keep = np.array([str(row["example_id"]) not in excluded for row in rows])
    tok, lm = model.load_tokenizer_and_model(train.MODEL_DIR, device)
    if legacy:
        if "gate_path" in cfg:
            require(cfg["source_sha256"] == train.source_hashes()
                    and cfg["precision"] == train.precision_info(device, cfg["gate_path"]), "Source/precision mismatch")
        net = model.AttentionDamped(lm, args.arm, gate_path=cfg.get("gate_path", "P0")).to(device)
        net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True), strict=True)
        batcher = model.make_batches
    else:
        net = dt.reload_model(decision.Decision(lm, args.arm).to(device), folder / "best.pt")
        batcher = partial(decision.make_batches, tree_mode=cfg["tree"])
    try:
        require(sum(p.numel() for p in net.parameters() if p.requires_grad) == cfg["params"], "Parameter mismatch")
        logits = replay(net.eval().requires_grad_(False), rows, tok, device, k, ref, batcher,
                        neutral=cfg.get("tree") == "R2C")
    finally:
        net.remove_gate_hooks()
    results, outputs = analyze(logits, arrays["gold"], keep)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "dev.npz").open("xb") as fp:
        np.savez_compressed(fp, **arrays, **outputs)
    write(out / "excluded.json", excluded)
    write(out / "summary.json", dict(**vars(args), split="dev", k=k, n_all=len(rows), excluded=len(excluded),
          orders=NAMES, original_exact=True, original_full_pct=float(100 * (ref.argmax(1) == arrays["gold"]).mean()),
          source_sha256=hashes, script_sha256=sha(Path(__file__)), scores_sha256=sha(out / "dev.npz"),
          environment=train.env_info(device, train.MODEL_DIR), metrics=results,
          reference="https://arxiv.org/pdf/2611.31174#page=2",
          convention="Four rotations. Argmax ties favor earliest displayed slot. Pairwise flip uses six unordered "
                     "pairs after content mapping. All metrics except original_full_pct exclude flagged IDs."))
    print(out, results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--source-run")
    parser.add_argument("--arm")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--run-id", default="perm01")
    args = parser.parse_args()
    if args.preview:
        print(json.dumps(exclusions(dev_rows()), ensure_ascii=False, indent=2))
    elif args.source_run and args.arm:
        run(args)
    else:
        parser.error("Specify --source-run and --arm")
