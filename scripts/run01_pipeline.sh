#!/bin/bash
# Persistent sequential runner for RUN-01 with exclusive GPU lock, idle-stability wait,
# optional pre-flight smoke gate, and per-stage auto-audit.
# Usage:
#   run01_pipeline.sh --plan PLAN --root ROOT --supervision MODE --gpu GPU \
#       --log LOG --lock LOCK [--wait-gpu-sec SEC] [--smoke-out DIR] RUN1 [RUN2 ...]
set -euo pipefail
umask 077

repo_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo_root"
source scripts/server_env.sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TZ=Asia/Shanghai

plan=""
root=""
supervision="full_vocab"
gpu=""
log_file=""
lock_file=""
wait_gpu_sec=0
smoke_out=""
runs=()

while (( $# > 0 )); do
    case "$1" in
        --plan) plan=$2; shift 2 ;;
        --root) root=$2; shift 2 ;;
        --supervision) supervision=$2; shift 2 ;;
        --gpu) gpu=$2; shift 2 ;;
        --log) log_file=$2; shift 2 ;;
        --lock) lock_file=$2; shift 2 ;;
        --wait-gpu-sec) wait_gpu_sec=$2; shift 2 ;;
        --smoke-out) smoke_out=$2; shift 2 ;;
        --) shift; runs+=("$@"); break ;;
        -*) echo "unknown arg: $1" >&2; exit 2 ;;
        *) runs+=("$1"); shift ;;
    esac
done

if [[ -z "$plan" || -z "$root" || -z "$gpu" || -z "$log_file" || -z "$lock_file" || ${#runs[@]} -eq 0 ]]; then
    echo "missing required arguments" >&2
    exit 2
fi

gpu_is_free() {
    local used apps
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 600 )) && [[ -z "$apps" ]]; then
        return 0
    fi
    GPU_BUSY_INFO="used=${used}MiB apps=${apps//$'\n'/,}"
    return 1
}

mkdir -p "$(dirname "$log_file")" "$(dirname "$lock_file")" "$root/stages"
exec >>"$log_file" 2>&1
trap 'echo "$(date -Is) exit=$?"' EXIT

echo "$(date -Is) pid=$$ gpu=$gpu plan=$plan root=$root supervision=$supervision smoke_out=${smoke_out:-none} runs=${runs[*]}"
exec 9>>"$lock_file"
flock -w 14400 9 || { echo "$(date -Is) lock timeout: $lock_file"; exit 2; }

deadline=$(( $(date +%s) + wait_gpu_sec ))
while true; do
    GPU_BUSY_INFO=""
    if gpu_is_free; then
        # Double-check after 30s so we do not race inside a gap between another user's scripts.
        echo "$(date -Is) GPU $gpu looks free, rechecking in 30s"
        sleep 30
        if gpu_is_free; then
            break
        fi
    fi
    now=$(date +%s)
    if (( now >= deadline )); then
        echo "$(date -Is) GPU $gpu busy: $GPU_BUSY_INFO"
        exit 3
    fi
    echo "$(date -Is) waiting for GPU $gpu ($GPU_BUSY_INFO)"
    sleep 60
done

export CUDA_VISIBLE_DEVICES="$gpu"
echo "$(date -Is) GPU $gpu acquired"
nvidia-smi -i "$gpu" --query-gpu=name,uuid,temperature.gpu,power.limit,driver_version,memory.used --format=csv
echo "$(date -Is) commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

if [[ -n "$smoke_out" ]]; then
    smoke_summary="$smoke_out/smoke_summary.json"
    if [[ -f "$smoke_summary" ]]; then
        echo "$(date -Is) smoke summary already present, verifying: $smoke_summary"
    else
        echo "$(date -Is) start pre-flight resume smoke test -> $smoke_out"
        "$PY" -u scripts/run01_smoke.py --plan "$plan" --out "$smoke_out" --gpu "$gpu"
    fi
    CUDA_VISIBLE_DEVICES="" "$PY" - "$smoke_summary" <<'PY'
import json, pathlib, sys
s = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert s.get("ok") is True and s.get("base_hash_match") is True
assert s.get("unseen_lock_blocked") is True and s.get("compare_exists") is True
assert s.get("nonzero_bases_f_add", 0) >= 1
print("smoke gate verified:", s["elapsed_s"], "s replayed:", s["f_add"]["replayed"])
PY
fi

for spec in "${runs[@]}"; do
    stage_marker="$root/stages/${spec}.json"
    complete_file="$root/${spec}/complete.json"
    if [[ -f "$complete_file" && -f "$stage_marker" ]]; then
        echo "$(date -Is) skip completed $spec (re-auditing)"
        CUDA_VISIBLE_DEVICES="" "$PY" -u scripts/audit_run.py --plan "$plan" --root "$root" "$spec"
        continue
    fi
    if ! gpu_is_free; then
        sleep 3
        if ! gpu_is_free; then
            echo "$(date -Is) GPU $gpu became busy before $spec: $GPU_BUSY_INFO"
            exit 3
        fi
    fi
    echo "$(date -Is) start run $spec"
    if [[ ! -f "$complete_file" ]]; then
        "$PY" -u scripts/online_loop.py \
            --plan "$plan" \
            --root "$root" \
            --supervision "$supervision" \
            "$spec"
    else
        echo "$(date -Is) found complete.json for $spec, running audit only"
    fi
    echo "$(date -Is) start audit $spec"
    CUDA_VISIBLE_DEVICES="" "$PY" -u scripts/audit_run.py --plan "$plan" --root "$root" "$spec"
    CUDA_VISIBLE_DEVICES="" "$PY" - "$stage_marker" "$spec" "$plan" "$root" "$supervision" <<'PY'
import datetime, json, pathlib, sys
marker, spec, plan, root, supervision = sys.argv[1:6]
tmp = pathlib.Path(marker + ".tmp")
tmp.write_text(json.dumps({
    "spec": spec,
    "plan": plan,
    "root": root,
    "supervision": supervision,
    "audit_ok": True,
    "finished_at": datetime.datetime.now().astimezone().isoformat(),
}, ensure_ascii=False, sort_keys=True) + "\n")
tmp.replace(marker)
PY
    echo "$(date -Is) complete stage $spec"
done

echo "$(date -Is) all stages complete: ${runs[*]}"
