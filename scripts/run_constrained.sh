#!/bin/bash
set -eu
cd /mnt/data1/lhf/AsyncSTM
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=3
exec >>logs/overnight1220/constrained.log 2>&1
date -Is
exec 9>logs/overnight1220/pilot.lock
flock -w 1800 9 || exit 2
check_gpu() {
    for attempt in 1 2 3 4; do
        local used
        used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)
        echo "GPU3 used $used MiB"
        if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 600 )); then return 0; fi
        sleep 3
    done
    exit 3
}
check_gpu
date -Is
"$PY" -u scripts/reference_constrained.py --ids outputs/dec19/ids.csv --out outputs/dec19/constrained --per-class 5 --seed 0
for name in constrained pilot; do
    check_gpu
    "$PY" -u scripts/probe.py "outputs/dec19/$name"
done
date -Is
