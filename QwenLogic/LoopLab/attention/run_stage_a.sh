#!/usr/bin/env bash
set -euo pipefail
set -C

usage() {
    echo "Usage: $0 --run-prefix NAME [--gpu 2] [--seed 42] [--micro-scale 1.0] [--dry-run]"
}
fail() { echo "$*" >&2; exit 1; }

prefix=
card=2
seed=42
scale=1.0
dry=0
while (($#)); do
    case "$1" in
        --run-prefix) prefix=${2:?missing prefix}; shift 2 ;;
        --gpu) card=${2:?missing GPU index}; shift 2 ;;
        --seed) seed=${2:?missing seed}; shift 2 ;;
        --micro-scale) scale=${2:?missing scale}; shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) usage; exit ;;
        *) usage >&2; exit 2 ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$(cd ../.. && pwd -P)
python="$root/.venv/bin/python"
[[ -x "$python" ]] || fail "Missing $python"
[[ $prefix =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ && $prefix != reference ]] || fail "Invalid run prefix"
[[ $card =~ ^(0|[1-9][0-9]*)$ ]] || fail "Invalid physical GPU index"
[[ $seed =~ ^(0|[1-9][0-9]{0,9})$ ]] && ((seed <= 4294967295)) || fail "Invalid seed"
[[ $scale =~ ^(1([.]0+)?|0?[.][0-9]*[1-9][0-9]*)$ && ${#scale} -le 32 ]] || fail "Expected decimal 0 < micro-scale <= 1"

base="$root/.local/attention"
logs="$base/$prefix/logs"
dirs=("$base/$prefix" "$base/$prefix-check" "$base/$prefix-smoke")
for dir in "${dirs[@]}"; do
    [[ ! -e "$dir" && ! -L "$dir" ]] || fail "Refusing to reuse $dir"
done
if (( ! dry )); then
    [[ ${ATTENTION_DEVICE:-} != [Cc][Pp][Uu] ]] || fail "Unset ATTENTION_DEVICE=cpu before launching"
    mkdir -p -- "$base"
    mkdir -- "${dirs[@]}"
    mkdir -- "$logs"
fi

export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 ATTENTION_TEST_REAL=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONOPTIMIZE
gpu=("$python" ../RecurStudy/run_on_card.py "$card")
arms=(B0 E0 E1 E2 E3)

run() {
    local log="$logs/$1.log"
    shift
    printf '%q ' "$@"
    printf '> %q 2>&1\n' "$log"
    if (( ! dry )); then
        "$@" >"$log" 2>&1 || {
            local status=$?
            echo "Failed ($status), see $log" >&2
            exit "$status"
        }
    fi
}

run unit "$python" -m unittest -v test_attention
run model_sha256 "$python" -I -S - <<'PY'
import hashlib
import json
from pathlib import Path

files = json.loads(Path("../repo.json").read_text(encoding="utf8"))["Data"]["Files"]
if not files:
    raise SystemExit("Empty model manifest")
for record in files:
    path = Path("../model") / record["Path"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(digest, path, flush=True)
    if digest != record["Sha256"] or path.stat().st_size != record["Size"]:
        raise SystemExit(f"Model checksum or size mismatch: {path}")
PY
run preflight "${gpu[@]}" attention_train.py --preflight --run-id "$prefix-check"
if (( ! dry )); then
    "$python" -I -S -c '
import json, sys
with open(sys.argv[1], encoding="utf8") as stream:
    result = json.load(stream)
if not result["ok"] or result["device"] != "cuda":
    raise SystemExit("Preflight did not pass on CUDA")
' "$base/$prefix-check/preflight.json"
fi
for arm in "${arms[@]}"; do
    run "smoke_$arm" "${gpu[@]}" attention_train.py --smoke --run-id "$prefix-smoke" \
        --arm "$arm" --seed "$seed" --micro-scale "$scale"
done
for arm in "${arms[@]}"; do
    run "train_$arm" "${gpu[@]}" attention_train.py --run-id "$prefix" \
        --arm "$arm" --seed "$seed" --micro-scale "$scale"
    run "dev_$arm" "${gpu[@]}" attention_eval.py --run-id "$prefix" \
        --arm "$arm" --seed "$seed" --split dev
done
run report "$python" attention_report.py --run-id "$prefix" --split dev --seeds "$seed" --arms "${arms[@]}"
run verify "$python" attention/verify_pilot.py --run-id "$prefix" --seed "$seed"
