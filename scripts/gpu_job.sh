#!/bin/bash
# systemd-run --user --collect --unit=asyncstm-... /bin/bash "$PWD/scripts/gpu_job.sh" NAME SCRIPT [args...]
set -euo pipefail
umask 077
cd /mnt/data1/lhf/AsyncSTM
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 TZ=Asia/Shanghai
name=$1
shift
exec >>"logs/overnight1220/$name.log" 2>&1
trap 'echo "$(date -Is) exit=$?"' EXIT
echo "$(date -Is) pid=$$ $*"
exec 9>>logs/overnight1220/pilot.lock
flock -w 14400 9 || exit 2
for attempt in 1 2 3 4; do
    used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 600 )); then break; fi
    echo "GPU3 busy: $used MiB"
    if (( attempt >= 4 )); then exit 3; fi
    sleep 3
done
date -Is
nvidia-smi -i 3 --query-gpu=name,uuid,temperature.gpu,power.limit,driver_version,memory.used --format=csv
if [[ $1 == scripts/online_loop.py && ! -f outputs/dec20/clock/manifest.json ]]; then
    CUDA_VISIBLE_DEVICES="" "$PY" -u scripts/prepare_clock.py
fi
"$PY" -u "$@"
