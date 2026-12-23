#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
source scripts/server_env.sh

GPU="${GPU:-0}"
OUT_ROOT="${OUT_ROOT:-outputs/dec23/live_k10_500}"
LOG_FILE="${LOG_FILE:-logs/dec23/live_k10_500_gpu${GPU}.log}"
LOCK_FILE="${LOCK_FILE:-logs/dec23/gpu${GPU}.lock}"
N_GAMES="${N_GAMES:-500}"
K_AGENTS="${K_AGENTS:-10}"
METHODS="${METHODS:-add asyncstm local frozen}"

mkdir -p "$(dirname "$LOG_FILE")" "$OUT_ROOT"
exec 9>"$LOCK_FILE"
flock -n 9 || { echo "lock busy: $LOCK_FILE" >&2; exit 2; }

echo "$(date -Is) starting LIVE-REALSIM-01 gpu=$GPU out=$OUT_ROOT n=$N_GAMES K=$K_AGENTS methods=$METHODS"

check_gpu_idle() {
  local apps used
  apps="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')"
  used="$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if [[ -n "$apps" || "$used" -ge 600 ]]; then
    echo "$(date -Is) GPU $GPU not idle: used=${used}MiB apps=$apps" >&2
    return 1
  fi
}

check_gpu_idle
sleep 15
check_gpu_idle

export CUDA_VISIBLE_DEVICES="$GPU"

# Run methods sequentially (resumable per sealed episode JSON).
# shellcheck disable=SC2086
"$PY" -u scripts/realsim_gpu_loop.py \
  --root "$OUT_ROOT" \
  --n-games "$N_GAMES" \
  --k-agents "$K_AGENTS" \
  --seed 0 \
  --alpha 0.5 \
  --disconnect-frac 0.2 \
  --dwin-min-s 210 \
  --dwin-max-s 420 \
  --tau-gate 0.0 \
  --eta-norm 0.015 \
  $METHODS

echo "$(date -Is) starting dev_seen_48 frozen evaluation"
# shellcheck disable=SC2086
"$PY" -u scripts/realsim_gpu_eval.py \
  --root "$OUT_ROOT" \
  --panel logs/dev01/panels/dev_seen_48.csv \
  --ids outputs/dec19/ids.csv \
  --exclude outputs/dec20/clock/eval_ids.csv \
  --out "$OUT_ROOT/seen48" \
  --seed 0 \
  --shared-cuts 0 40 80 100 end \
  --local-agents 1 2 5 6 9 10 \
  $METHODS

echo "$(date -Is) all stages complete: $METHODS"
echo "$(date -Is) exit=0"
