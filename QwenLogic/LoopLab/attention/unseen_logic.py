"""U0-B. Prepare, predict once per seed without holdout labels, then score all five seeds together."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unicodedata

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if "--infer" not in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from verify_decision import REPO, ROOT, check, digest, match, read
from rank_audit import write

PROJECT = REPO/"QwenLogic"
SOURCE = ROOT/"usource01"
RAW = "7fc25ac440732a5fe9b849626f0fa0d98535312cc68806bcebf9f99aa355bf6b"
RAW_MD5 = "6551c4f5324940b09f358684fd3f1577"
LOCK = "074ea9b0808e149ec24c0550cc5480aff2c529b67638f44c0a9d291907775070"
SEEDS = (42,43,44,45,46)
ARMS = {"B0":[1], "T1C":[1,2,3]}
POINTS = ("B0","K1","K2","K3")
FIELDS = ("example_id","text","question","options")
MANIFESTS = ("national_manifest.json","RecurStudy/external/ceval_manifest.json",
             "RecurStudy/external/mtr_manifest.json","LoopLab/data/source.json")
REBUILT = {"data/external.json":"c966f24ca7b4c119bd011d8490aab58a76a360d05ae80581c797c374b6e39a4f",
           "data/extra.json":"d145dc85af8635c98bdfa895a02ecd04f7d72d3c210bb03e6c212589ec6ba346",
           "RecurStudy/external/ceval.json":"a258dbe40ee17708c829ff63a88f6f5f0eeba993c8a1a5351bcc03e4f423d17a",
           "RecurStudy/external/mtr.json":"411effe2ef2199dd7fea2c9221e7053409a474f9e9f55e4ae31bf62794216345"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ids_hash(rows):
    return sha("\n".join(str(r["example_id"]) for r in rows).encode())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def prior_ids(rev):
    files = git("ls-tree","-r","--name-only",rev,"QwenLogic").decode().splitlines()
    records, ids = {}, {}
    for file in files:
        if not file.endswith(".csv"):
            continue
        raw = git("show",rev+":"+file)
        lines = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
        header = next(lines)
        if "id" not in header:
            continue
        column = header.index("id")
        # Never interpret answers, predictions, or scores, including on the LogiQA test split.
        ids[file] = {row[column] for row in lines}
        records[file] = dict(sha256=sha(raw), unique_ids=len(ids[file]))
    return ids, records


def rebuild():
    """Run the exact tracked scripts in a private directory with copied data only."""
    raw, src = SOURCE/"raw/MTR-QA.json", SOURCE/"rebuild"
    check(raw.stat().st_size == 35834947 and digest(raw) == RAW and hashlib.md5(raw.read_bytes()).hexdigest() == RAW_MD5, "Wrong MTR-QA v1")
    rev = git("rev-parse","HEAD").decode().strip()
    hashes = {}
    def tracked(path):
        data = git("show",rev+":QwenLogic/"+path)
        check(data == (PROJECT/path).read_bytes(), f"Tracked file changed {path}")
        hashes[path] = sha(data)
        return data
    for rel in MANIFESTS:
        check((src/rel).read_bytes() == tracked(rel), f"Reconstructed manifest mismatch {rel}")
    fresh = read(src/MANIFESTS[-1])
    match(fresh, md5=RAW_MD5, seed=70139, eligible_logic=4570, previous_heldout=1536)
    expected = {**REBUILT, "LoopLab/data/fresh.json":fresh["fresh"]["sha256"],
                "LoopLab/data/aux_train.json":fresh["aux"]["sha256"]}
    for rel, wanted in expected.items():
        check(digest(src/rel) == wanted, f"Rebuilt data mismatch {rel}")
    prior, csv_files = prior_ids(rev)
    refs = {}
    with tempfile.TemporaryDirectory(prefix="mtr_split_") as directory:
        tmp = Path(directory)
        def copy(rel, data):
            target = tmp/rel
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        for rel in ("corpus.py","LoopLab/split_extra.py","RecurStudy/mtr.py"):
            check((src/rel).read_bytes() == tracked(rel), f"Rebuild source drift {rel}")
            copy(rel, tracked(rel))
        for rec in json.loads(tracked("data/source.json"))["files"]:
            name = rec["file"]
            check(name in ("train_zh.txt","dev_zh.txt","test_zh.txt"), "Unexpected LogiQA split")
            data = (src/"data"/name).read_bytes()
            check(sha(data) == rec["sha256"], "LogiQA source mismatch")
            copy("data/"+name, data)
            refs[name] = [{k:r[k] for k in FIELDS} for r in
                          (json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip())]
        for rel in ("data/external.json","data/extra.json","RecurStudy/external/ceval.json"):
            copy(rel,(src/rel).read_bytes())
        cmd = [sys.executable, "-I", "-B"]
        scripts = """import json,runpy,sys
sys.argv=['RecurStudy/mtr.py',sys.argv[1]]
runpy.run_path(sys.argv[0])
sys.argv[0]='LoopLab/split_extra.py'
s=runpy.run_path(sys.argv[0])
with open('logic.json','x') as fp:
 json.dump(s['logic'],fp)
"""
        subprocess.run([*cmd,"-c",scripts,str(raw)], cwd=tmp, stdout=subprocess.DEVNULL, check=True)
        for rel in (*MANIFESTS[2:], *expected):
            check(digest(tmp/rel) == digest(src/rel), f"Original split mismatch {rel}")
        logic = read(tmp/"logic.json")
    for rel in expected:
        refs[Path(rel).stem] = read(src/rel)
    for key, n in (("external",40),("extra",53),("ceval",97),("mtr",1536),("fresh",1024),("aux_train",5120)):
        check(len(refs[key]) == n == len({r["example_id"] for r in refs[key]}), f"Invalid {key} IDs")
    check(len(logic) == 4570 and logic[:1024] == refs["fresh"] and logic[1024:4096] == refs["aux_train"][:3072],
          "Logic partition mismatch")
    old = refs["mtr"]+refs["fresh"]+refs["aux_train"]
    candidates = logic[4096:]
    check(len(candidates) == 474 and len({r["example_id"] for r in old+candidates}) == len(old)+474,
          "Overlapping MTR partitions")
    original = read(raw)
    for row in old+candidates:
        i = int(row["example_id"].removeprefix("mtr-"))
        srcrow = original[i]
        check(row["example_id"] == f"mtr-{i}" and row["text"] == srcrow["instruction"].strip()
              and row["options"] == [s.strip() for s in re.split(r"([A-D])、",srcrow["question"].strip())[2::2]]
              and row["answer"] == "ABCD".index(srcrow["answer"]), "Original MTR row mismatch")
    for group, fn in (("external","exam"),("extra","extra")):
        check({r["example_id"] for r in refs[group]} == prior[f"QwenLogic/results/{fn}-answers.csv"],
              f"Historical {group} ID mismatch")
    for filename, groups in (("LoopLab/predictions.csv", ("external","extra","ceval","mtr","fresh")),
                             ("RecurStudy/predictions-42.csv", ("external","extra","ceval","mtr"))):
        known = {r["example_id"] for group in groups for r in refs[group]}
        check(known <= prior["QwenLogic/"+filename], f"Historical source mismatch {filename}")
    provenance = dict(git=rev, source=fresh["source"], license=fresh["license"], credit=fresh["credit"],
                      raw_rows=len(original), raw_bytes=raw.stat().st_size,
                      raw_sha256=RAW, raw_md5=RAW_MD5, tracked_sha256=hashes, rebuilt_sha256=expected,
                      split_manifest=fresh, historical_csv=csv_files, candidate_ids_sha256=ids_hash(candidates),
                      sources={k:dict(n=len(v),ids_sha256=ids_hash(v)) for k,v in refs.items()})
    return candidates, refs, set.union(*prior.values()), provenance


def norm(text):
    return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",text)).lower()


def choices(row):
    return sorted(norm(re.sub(r"^[A-D]\s*[、.．:：)）]","",x.strip(),flags=re.I)) for x in row["options"])


def stems(r):
    return sorted({norm(r["text"]), norm(r["text"]+r["question"])}-{""})


def grams(text):
    return {text[i:i+6] for i in range(len(text)-5)}


def defects(row):
    options = choices(row)
    if len(options) != 4 or not all(options) or options == list("abcd"):
        yield "missing_option"
    if len(set(options)) != len(options):
        yield "duplicate_option"
    if not stems(row):
        yield "empty_stem"
    text = unicodedata.normalize("NFKC","\n".join([row["text"],row["question"],*row["options"]]))
    if re.search(r"如下[图表]|[上下左右]图|图中|图示|如图|图所示|见图|下表|表中所示|如表|\ufffc|\ufffd|示意图|展开图|下列图形|两套图形|图形的规律|图[一二三四1-9]|"
                 r"<img|!\[.*?\]\(|\.(?:png|jpg|gif)\b|[图表]片缺失",text,re.I):
        yield "figure"
    if re.search(r"(?:正确|参考|标准|本题)?答案\s*(?:为|是|选|应选|[:=])?\s*[\[【(]?\s*[A-D](?![a-z])|"
                 r"(?:故选|本题选|正确选项是|正确选项为|应选择)\s*[:：]?\s*[A-D]|"
                 r"(?:答案解析|试题解析|参考答案|正确答案)\s*[:：]|<\|(?:im_|endof)",text,re.I):
        yield "answer_leak"


def screen(candidates, refs, known):
    """Index only candidate grams. Exclude both members of each internal match."""
    reasons = [set() for _ in candidates]
    by_id, by_choice, exact, prefix, postings = (defaultdict(set) for _ in range(5))
    sizes = {}
    for i, row in enumerate(candidates):
        rid = row["example_id"]
        by_id[rid].add(i)
        reasons[i].update(defects(row))
        if rid in known:
            reasons[i].add("git_id")
        sig = "|".join(choices(row))
        if len(sig) >= 19:
            by_choice[sig].add(i)
        for s in stems(row):
            exact[s].add(i)
            if len(s) >= 48:
                prefix[s[:48]].add(i)
            g = grams(s)
            sizes[i,s] = len(g)
            for token in g:
                postings[token].add((i,s))
    for name, items in [*refs.items(), ("candidate", candidates)]:
        for j, row in enumerate(items):
            rid = str(row["example_id"])
            def mark(i, why):
                if name != "candidate" or i != j:
                    reasons[i].add(f"{why}:{name}:{rid}")
            for i in by_id.get(rid, ()):
                mark(i,"same_id")
            for i in by_choice.get("|".join(choices(row)), ()):
                mark(i,"same_options")
            for s in stems(row):
                for i in exact.get(s, ()):
                    mark(i,"same_stem")
                if len(s) >= 48:
                    for i in prefix.get(s[:48], ()):
                        mark(i,"prefix48")
                g = grams(s)
                counts = Counter(key for token in g for key in postings.get(token, ()))
                for (i, candidate), n in counts.items():
                    a,b = sizes[i,candidate],len(g)
                    if 2*n >= a+b-n:
                        mark(i,"jaccard")
                    if n >= max(18,.75*min(a,b)):
                        mark(i,"containment")
    excluded, keep = [], []
    for row, why in zip(candidates,reasons,strict=True):
        if why:
            excluded.append(dict(example_id=row["example_id"],reasons=sorted(why)))
        else:
            keep.append(row)
    return keep, excluded


def root_for(run):
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}",run) and run not in
          {"decision01","t101","u001","reference","ulock02","usource01"}, "Invalid run ID")
    path = ROOT/run
    check(path.resolve() == path, "Symlinked output")
    return path


def frozen_write(path, value, mode=0o444):
    write(path, value)
    path.chmod(mode)
    return digest(path)


def lock_info():
    path = ROOT/"ulock02"/"lock.json"
    check(digest(path) == LOCK, "Unexpected U0 protocol lock")
    lock = read(path)
    match(lock, batch="u001", seeds=list(SEEDS), new=[45,46])
    return lock


def seal(root, keep, excluded, source):
    check(keep and len(set(r["example_id"] for r in keep)) == len(keep), "Empty or repeated retained IDs")
    prompts = [{k: r[k] for k in FIELDS} for r in keep]
    labels = [dict(example_id=r["example_id"], answer=r["answer"]) for r in keep]
    counts = Counter(k for row in excluded for k in {s.split(":")[0] for s in row["reasons"]})
    root.mkdir(parents=True, exist_ok=False)
    (root/"sealed").mkdir(mode=0o700)
    files = {"prompts.json":frozen_write(root/"prompts.json", prompts),
             "sealed/labels.json":frozen_write(root/"sealed/labels.json",labels,0o400),
             "excluded.json":frozen_write(root/"excluded.json", excluded)}
    summary = dict(run_id=root.name, created_utc=now(), source=source, candidate_n=len(keep)+len(excluded),
                   retained=len(keep), excluded=len(excluded), excluded_by_reason=dict(counts),
                   rules=dict(norm="NFKC, lowercase, remove punctuation/whitespace/underscores",
                              keys=["source_id","git_csv_id","stem","stem+question","prefix48","sorted_options"],
                              option_signature_min=19, options="remove option labels, reject normalized empty or only ABCD placeholders",
                              ngram=6, jaccard=.50, overlap_min=18, containment=.75,
                              internal="remove both", defects=["empty_stem","missing_option","duplicate_option",
                                                              "figure","answer_leak"]),
                   files=files, ids_sha256=ids_hash(prompts), code_sha256=digest(Path(__file__)),
                   protocol_sha256=digest(HERE/"short_loop_holdout.md"), lock_sha256=LOCK,
                   seeds=list(SEEDS), budgets=ARMS, primary="K3-B0", bootstrap=dict(seed=62194, draws=10000))
    frozen_write(root/"manifest.json",summary)
    return summary


def prepare(root):
    check(not root.exists(), "Run already exists")
    lock_info()
    candidates, refs, known, source = rebuild()
    keep, excluded = screen(candidates, refs, known)
    meta = seal(root, keep, excluded, source)
    print(root/"manifest.json",digest(root/"manifest.json"),"retained",len(keep),"excluded",meta["excluded_by_reason"])


def prompts(root):
    meta = read(root/"manifest.json")
    match(meta, run_id=root.name, candidate_n=474, code_sha256=digest(Path(__file__)), lock_sha256=LOCK,
          seeds=list(SEEDS), budgets=ARMS, primary="K3-B0", protocol_sha256=digest(HERE/"short_loop_holdout.md"))
    match(meta["source"], raw_sha256=RAW, raw_md5=RAW_MD5)
    for filename in ("prompts.json","excluded.json"):
        check(digest(root/filename) == meta["files"][filename], "Frozen data changed")
    rows = read(root/"prompts.json")
    check(meta["retained"] == len(rows) == len({r["example_id"] for r in rows})
          and len(rows)+meta["excluded"] == 474 and ids_hash(rows) == meta["ids_sha256"]
          and all(set(r) == set(FIELDS) and not list(defects(r)) for r in rows), "Invalid unlabeled input")
    return rows, meta


def source_run(arm, seed):
    return ("decision01" if arm == "B0" else "t101") if seed <= 44 else "u001"


def checkpoint(lock, arm, seed):
    """Validate source and selected weights without opening any dev scores, raw datasets or labels."""
    run = source_run(arm,seed)
    folder = ROOT/run/arm/f"s{seed}"
    cfg, train = [read(folder/f) for f in ("config.json","train.json")]
    check({k:v for k,v in cfg.items() if k not in ("environment","seed","run_id")} == lock["arms"][arm],
          "Locked arm configuration mismatch")
    match(cfg, seed=seed, run_id=run, arm=arm, budgets=ARMS[arm], deterministic=True, smoke=False, short=False)
    for file, expected in cfg["source_sha256"].items():
        check(digest(REPO/file) == expected, f"Model code changed {file}")
    hashes = {name:digest(folder/name) for name in ("best.pt","train.json","config.json")}
    if seed <= 44:
        for name, value in hashes.items():
            check(lock["checksums"][str((folder/name).relative_to(REPO))] == value, f"Locked {name} changed")
    match(train, run_id=run, seed=seed, arm=arm, updates=801, smoke=False, short=False, deterministic=True,
          checkpoint_sha256=hashes["best.pt"], config_sha256=hashes["config.json"], selection_k=ARMS[arm][-1])
    history = train["history"]
    check(len(history)==3, "Incomplete selected model")
    chosen = max(range(3),key=lambda i:(history[i]["dev"]["correct"], -history[i]["dev"]["nll"]))
    match(train, chosen=chosen+1)
    check(history[chosen]["selected"],"Checkpoint selection")
    return folder/"best.pt", dict(source_run=run,chosen=chosen+1,source_hashes=hashes)


def batch_rows(rows,tok,device):
    """Original prompt and length-sorted batching. No labels or placeholder labels."""
    import torch
    import extract
    seq = extract.prepare(rows,tok)
    groups = []
    for i in sorted(range(len(seq)),key=lambda j:len(seq[j][0])):
        if not groups or (len(groups[-1])+1)*len(seq[i][0]) > 9500:
            groups.append([])
        groups[-1].append(i)
    batches = []
    for group in groups:
        length = max(len(seq[i][0]) for i in group)
        x = [seq[i][0]+[0]*(length-len(seq[i][0])) for i in group]
        pos = [seq[i][1] for i in group]
        batches.append(tuple(torch.tensor(a, device=device) for a in (x,pos,group)))
    check(sorted(i for group in groups for i in group) == list(range(len(rows))),"Missing prompt")
    return batches, sum(len(ids) for ids,_ in seq)


def predict(net,batches,n,ks):
    import torch
    from attention import decision_train as dt
    device = batches[0][0].device
    outputs, costs = [], {}
    net.eval()
    with torch.no_grad():
        for k in ks:
            scores = torch.empty((n,4),device=device)
            dt.sync(device, reset=True)
            start = time.perf_counter()
            with dt.autocast_ctx(device):
                for x,pos,ix in batches:
                    scores[ix] = net(x,pos,k).float()
            dt.sync(device)
            seconds = time.perf_counter()-start
            check(torch.isfinite(scores).all(),"Nonfinite prediction")
            costs[str(k)] = dict(batch_count=len(batches),seconds=seconds,ms_per_sample=1000*seconds/n,
                                 peak_gib=dt.peak(device), depth=28+4*(k-1),
                                 layer_tokens=sum(x.numel() for x,_,_ in batches)*(28+4*(k-1)))
            outputs.append(scores.cpu().numpy())
    return np.stack(outputs,axis=1),costs


def cell(root,arm,seed):
    path = root/arm/f"s{seed}"
    check(path.resolve() == path, "Output symlink")
    return path


def infer(root,seed):
    import torch
    from attention import decision_train as dt, short_joint
    from attention.preservation_timing import card
    gpu = card()
    check(seed in SEEDS, "Expected seed 42..46")
    lock = lock_info()
    rows, meta = prompts(root)
    outputs = {a:cell(root,a,seed) for a in ARMS}
    check(not any(p.exists() for p in outputs.values()), "Already reserved or scored seed")
    sources = {a:checkpoint(lock,a,seed) for a in ARMS}
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    device = dt.select_device()
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "Expected one CUDA GPU")
    precision = dt.tr.precision_info(device,"P0")
    precision.update(deterministic=True,readout="float32",cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    model_hashes = dt.tr.model_hashes(dt.tr.MODEL_DIR)
    for arm in ARMS:
        match(lock["arms"][arm],precision=precision,model_sha256=model_hashes)
    tok,lm = dt.load_tokenizer_and_model(dt.tr.MODEL_DIR,device)
    batches,valid = batch_rows(rows,tok,device)
    ids = np.array([r["example_id"] for r in rows])
    # Reserve both cells before the first model sees any question.
    for folder in outputs.values():
        folder.mkdir(parents=True, exist_ok=False)
    for arm,ks in ARMS.items():
        folder = outputs[arm]
        path,record = sources[arm]
        net = dt.Decision(lm,"B0") if arm == "B0" else short_joint.ShortJoint(lm,"T1C")
        dt.reload_model(net.to(device),path).requires_grad_(False)
        start = now()
        z,costs = predict(net,batches,len(rows),ks)
        with (folder/"predictions.npz").open("xb") as fp:
            np.savez_compressed(fp,ids=ids,logits=z,budgets=np.array(ks))
        frozen_write(folder/"summary.json",dict(**record,run_id=root.name,arm=arm,seed=seed,budgets=ks,
                     n=len(rows),ids_sha256=meta["ids_sha256"],manifest_sha256=digest(root/"manifest.json"),
                     predictions_sha256=digest(folder/"predictions.npz"),precision=precision,card=gpu,
                     start_utc=start,end_utc=now(),latency=costs,valid_tokens=valid,
                     padded_tokens=sum(x.numel() for x,_,_ in batches),warmup_batches=0))
        print(arm,seed,"saved",len(rows),flush=True)


def complete(root):
    paths = [cell(root,arm,seed) for seed in SEEDS for arm in ARMS]
    check(all((p/"summary.json").is_file() and (p/"predictions.npz").is_file() for p in paths),
          "All five paired seeds must be complete before opening labels")


def predictions(root, rows, meta):
    from short_joint_witness import CARDS
    lock = lock_info()
    expected = np.array([r["example_id"] for r in rows])
    archives, costs = defaultdict(list), []
    protocol = {}
    seal_hash = digest(root/"manifest.json")
    for seed in SEEDS:
        for arm,ks in ARMS.items():
            path = cell(root,arm,seed)
            rec = read(path/"summary.json")
            _, src = checkpoint(lock,arm,seed)
            match(rec,**src,run_id=root.name,arm=arm,seed=seed,budgets=ks,n=len(rows),
                  ids_sha256=meta["ids_sha256"],manifest_sha256=seal_hash,precision=lock["arms"][arm]["precision"],
                  warmup_batches=0,predictions_sha256=digest(path/"predictions.npz"))
            gpu = rec["card"]
            check(gpu["physical_index"] in (3,4) and CARDS.get(gpu["uuid"]) == gpu["physical_index"], "Unexpected GPU")
            with np.load(path/"predictions.npz",allow_pickle=False) as data:
                check(set(data.files) == {"ids","budgets","logits"} and np.array_equal(data["ids"],expected)
                      and np.array_equal(data["budgets"],ks),"Mismatched prediction rows")
                z = data["logits"]
            check(z.dtype == np.float32 and z.shape == (len(rows),len(ks),4) and np.isfinite(z).all(), "Bad logits")
            check(set(rec["latency"]) == set(map(str,ks)), "Missing latency")
            for j,k in enumerate(ks):
                key = "B0" if arm=="B0" else f"K{k}"
                archives[key].append(z[:,j])
                tm = rec["latency"][str(k)]
                depth = 28+4*(k-1)
                match(tm, depth=depth, layer_tokens=rec["padded_tokens"]*depth)
                shape = rec["valid_tokens"],rec["padded_tokens"],tm["batch_count"]
                check(0 < shape[0] <= shape[1] and 0 < shape[2] <= len(rows) and
                      protocol.setdefault("shape",shape) == shape and 0 < tm["peak_gib"] < np.inf and
                      0 < tm["seconds"] < np.inf and abs(tm["ms_per_sample"]-1000*tm["seconds"]/len(rows)) < 1e-8,
                      "Invalid cost")
            costs.append(rec)
    return {k:np.stack(v) for k,v in archives.items()}, costs


def analyze(z, gold, groups):
    import rank_audit as rank
    from baseline_audit import combination, decompose, paired
    check(set(z)==set(POINTS) and all(x.shape==(5,len(gold),4) for x in z.values()), "Incomplete scores")
    check(len(gold)==len(groups) and np.isin(gold,range(4)).all(),"Invalid labels")
    scores = {name:rank.stack([rank.rank_scores(row,gold) for row in matrix]) for name,matrix in z.items()}
    cohorts = {}
    slices = [("五种子",list(range(5))),("原三种子",[0,1,2]),("新两种子",[3,4])]
    for label, idx in slices+[(str(seed),[i]) for i,seed in enumerate(SEEDS)]:
        subset = {k:{f:v[idx] for f,v in item.items()} for k,item in scores.items()}
        metrics = {k:dict(rank.metrics(s),correct=int((s["rank"]==1).sum())) for k,s in subset.items()}
        changes = {}
        for a,b in (("K3","B0"),("K1","B0"),("K2","B0"),("K3","K1"),("K3","K2"),("K2","K1")):
            changes[a+"-"+b] = paired(subset[b],subset[a],groups)
        bits = combination(*(subset[k]["rank"]==1 for k in ("B0","K1","K3")))
        cohorts[label] = dict(seeds=[SEEDS[i] for i in idx],metrics=metrics,changes=changes,events=decompose(bits))
    return cohorts


def render(meta):
    cohorts, audit = meta["results"], meta["manifest"]
    primary = cohorts["五种子"]["changes"]["K3-B0"]
    lo,hi = primary["ci95"]
    verdict = "区间包含零，无法确认正收益。" if lo <= 0 <= hi else (
              "区间完全高于零，支持本次留出题上的正收益。" if lo > 0 else "区间完全低于零，支持本次留出题上的下降。")
    lines = ["# U0-B 项目内未用逻辑题单次验证", "",
             f"五种子主比较 K3−B0 为 {primary['delta_pp']:+.4f} 个百分点，95% 区间 [{lo:+.4f}, {hi:+.4f}]。{verdict}",
             "", f"历史合格逻辑题 4,570 道，扣除原有 4,096 道，审计 474 道。排除 {audit['excluded']} 道，"
             f"保留 {audit['retained']} 道，{meta['stems']} 个规范化题干。所有模型按原开发集协议选轮，"
             "原序、单次前向、独立预算。五组配对结果齐备后一次性读入标签。",
             "", "仅在本项目可追溯记录内排除已用样本。不能排除基座预训练见题、语义改写与同源考试风格。"
             "主比较按同题跨种子平均差再按题干配对重采样 10,000 次，随机种子 62194。"
             "区间不涵盖全部训练随机性。其余比较均为诊断，未校正多重比较。",
             "", "筛选使用题号、规范化题干及题干加问题、48 字共同前缀和长选项集合。"
             "去掉选项标号后排序并以竖线连接，长度至少 19 时比对。六字片段集合交并比至少 0.50，"
             "或交集至少 18 且覆盖较小集合至少 75% 时剔除。候选内部冲突两端均剔除。"
             "选项为空、仅含 ABCD 占位或重复，以及图表缺失、答案直泄等文字代理均在推理前锁定。",
             "", "排除原因按题计，允许重叠。"+"，".join(f"{k} {n}" for k,n in audit["excluded_by_reason"].items())+"。",
             "", "|种子|预算|正确/题次|准确率 %|Top2 %|平均名次|NLL|Brier|最大概率|ECE10|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        for key,m in c["metrics"].items():
            lines.append(f"|{name}|{key}|{m['correct']}/{m['n']}|{100*m['top1']:.4f}|{100*m['top2']:.4f}|"
                         f"{m['mean_rank']:.5f}|{m['nll']:.6f}|{m['brier']:.6f}|{m['confidence']:.6f}|{m['ece10']:.6f}|")
    lines += ["","ECE10 按最大概率分十个等宽箱。计数按模型种子与题目组成的题次合计。",
              "", "|种子|比较|差 pp|95% 区间|改对|改错|净增|换答|ΔNLL|ΔBrier|",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        for key,d in c["changes"].items():
            if name.isdigit() and key != "K3-B0":
                continue
            lines.append(f"|{name}|{key}|{d['delta_pp']:+.4f}|{d['ci95']}|{d['fixed']}|{d['spoiled']}|"
                         f"{d['net']:+d}|{d['changed']}|{d['delta_nll']:+.6f}|{d['delta_brier']:+.6f}|")
    lines += ["", "正误位序为独立 B0、T1C K1、T1C K3。1 代表正确。",
              "", "|种子|000|001|010|011|100|101|110|111|净恢复|净新增|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c in cohorts.items():
        evt = c["events"]
        lines.append(f"|{name}|"+ "|".join(map(str,evt["counts"].values()))+
                     f"|{evt['net_recovery']:+d}|{evt['net_new']:+d}|")
    lines += ["", "## 推理成本", "", "同一批划分，不使用留出题预热。延迟含首批开销，跨卡和不同负载仅供参考。"
              "层 token 含右填充，显存为 PyTorch 分配峰值，模型参数均为 596,049,920。",
              "", "|种子|物理卡|模型|预算|秒|毫秒/题|峰值 GiB|层 token|",
              "|---|---|---|---|---:|---:|---:|---:|"]
    for rec in meta["costs"]:
        for k,tm in rec["latency"].items():
            lines.append(f"|{rec['seed']}|{rec['card']['physical_index']}|{rec['arm']}|K{k}|{tm['seconds']:.4f}|"
                         f"{tm['ms_per_sample']:.4f}|{tm['peak_gib']:.3f}|{tm['layer_tokens']}|")
    lines += ["", audit["source"]["credit"]+"。[MTR-QA V1](https://doi.org/10.57760/sciencedb.23774)，"
              "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。"
              "原题经解析、去除解释、排重、筛选、重排和标签分离，仅在本机保存。"]
    return "\n".join(lines)+"\n"


def report(root):
    out = root/"reports"/"unseen"
    check(not out.exists() and out.resolve()==out,"Report already sealed or invalid output")
    complete(root)
    rows,meta = prompts(root)
    z,costs = predictions(root,rows,meta)
    path = root/"sealed"/"labels.json"
    check(path.resolve()==path and digest(path)==meta["files"]["sealed/labels.json"], "Label digest mismatch")
    groups = np.unique([norm(row["text"]) for row in rows],return_inverse=True)[1]
    check(len(set(groups))==len(rows),"Repeated retained stems")
    out.mkdir(parents=True,exist_ok=False)
    labels = read(path)
    check([r["example_id"] for r in labels] == [r["example_id"] for r in rows], "Label order mismatch")
    gold = np.array([r["answer"] for r in labels])
    result = dict(manifest=meta,manifest_sha256=digest(root/"manifest.json"),utc=now(),
                  costs=costs,stems=len(set(groups)),results=analyze(z,gold,groups))
    text = render(result)
    frozen_write(out/"summary.json",result)
    with (out/"report.md").open("x",encoding="utf8") as fp:
        fp.write(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    for name in ("prepare","infer","report"):
        modes.add_argument("--"+name,action="store_true")
    p.add_argument("--run-id",required=True)
    p.add_argument("--seed",type=int,choices=SEEDS)
    args = p.parse_args()
    if args.infer != (args.seed is not None):
        p.error("--seed is required only with --infer")
    root = root_for(args.run_id)
    if args.prepare:
        prepare(root)
    elif args.infer:
        infer(root,args.seed)
    else:
        report(root)


if __name__ == "__main__":
    main()
