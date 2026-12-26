#!/usr/bin/env bash
# systemd --user, one queue per GPU. Start from a clean, verified code version.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
umask 077
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu=${1:?gpu}
cut=${2:?cut}
[[ $gpu =~ ^[0-9]+$ && ( $cut == 0 || $cut == 20 ) ]] || exit 2
export CUDA_VISIBLE_DEVICES="$gpu"
logs=logs/dec26_factorial
exec 8>>"$logs/cut$cut.lock"
flock -n 8 || exit 3
exec 9>>"$logs/gpu$gpu.lock"
flock -n 9 || exit 4
for item in A42 B42 C42 D42 B0 D0 B1 D1; do
    arm=${item:0:1}
    seed=${item:1}
    id="${arm}_p${cut}_s${seed}"
    out="outputs/dec26_factorial/$id"
    log="$logs/$id.log"
    donefile="$logs/$id.done.json"
    if [[ -s $donefile && -s $out/summary.json && -s $out/audit.json ]] &&
        grep -q '"rc":0,' "$donefile"; then continue; fi
    [[ -d $out && -f $log ]] || exit 5
    if [[ -f $donefile ]]; then mv "$donefile" "$donefile.$(date +%s)"; fi
    echo "[$(date -Is)] $id GPU=$gpu seed=$seed" >>"$log"
    export PYTHONHASHSEED="$seed"
    rc=0
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ ! $used =~ ^[0-9]+$ || $used -gt 600 || -n $pids ]]; then
        echo "GPU busy ($used MiB), stop before launch" >>"$log"
        rc=6
    else
        "$PY" -u scripts/factorial_seen.py --cut "$cut" --arm "$arm" --seed "$seed" >>"$log" 2>&1 || rc=$?
    fi
    printf '{"rc":%d,"id":"%s","finished":"%s"}\n' "$rc" "$id" "$(date -Is)" >"$donefile.tmp"
    mv "$donefile.tmp" "$donefile"
    echo "[$(date -Is)] $id rc=$rc" | tee -a "$log"
    (( rc == 0 )) || exit "$rc"
    sleep 2
done
