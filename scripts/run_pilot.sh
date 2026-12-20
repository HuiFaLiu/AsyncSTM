#!/bin/bash
set -eu
cd /mnt/data1/lhf/AsyncSTM
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=3
exec >>logs/overnight1220/pilot.log 2>&1
date -Is
exec 9>logs/overnight1220/pilot.lock
flock -n 9 || exit 2
[[ $(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 600 ]] || exit 3
exec "$PY" -u scripts/reference.py --ids outputs/dec19/ids.csv --out outputs/dec19/pilot --per-class 5 --seed 0
