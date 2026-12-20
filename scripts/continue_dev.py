"""Finite experiment queue. No timers or retries of complete runs; lock held by gpu_job.sh."""
import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

from async_stm.sim.store import dump, read

ROOT = Path("outputs/dec20")
CUTOFF = 1797732000
FIXED = ["F-add", "F-frozen", "F-stale"]
DYNAMIC = ["D-add", "D-stale", "D-frozen"]


def log(*args):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def idle_gpu():
    for i in range(4):
        used = int(subprocess.check_output(
            ["nvidia-smi","-i","3","--query-gpu=memory.used","--format=csv,noheader,nounits"]))
        if used < 600:
            return
        if i < 3:
            time.sleep(3)
    raise RuntimeError(f"GPU3 occupied ({used} MiB), queue halted")


def stage(name, *args, gpu=True):
    marker = ROOT/"stages"/(name+".json")
    if marker.exists():
        if read(marker)["args"] != list(args):
            raise ValueError("stage arguments changed")
        log("verified stage already ran", name)
        return
    if time.time() >= CUTOFF:
        log("fixed deadline reached, no new stage")
        sys.exit(0)
    if gpu:
        idle_gpu()
    start = time.time()
    log("starting", name, *args)
    subprocess.run([sys.executable, "-u", *args], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="3" if gpu else ""))
    dump(marker,dict(start=start,end=time.time(),args=args))
    log("complete", name)


def main():
    if not all((ROOT/spec/"complete.json").exists() for spec in FIXED):
        raise RuntimeError("F jobs did not finish cleanly. Inspect dev-f.log before resuming.")
    stage("fixed_seen","scripts/frozen_seen.py","--external",*FIXED)
    stage("fixed_summary","scripts/summarize_seen.py",*FIXED,gpu=False)
    stage("dynamic","scripts/online_loop.py",*DYNAMIC)
    stage("dynamic_seen","scripts/frozen_seen.py",*DYNAMIC)
    stage("dynamic_summary","scripts/summarize_seen.py",*DYNAMIC,gpu=False)
    stage("forks","scripts/frozen_seen.py","--forks")
    stage("fork_summary","scripts/summarize_seen.py","--forks",gpu=False)
    stage("ref60","scripts/extend_reference.py","--extend","holdout")
    stage("probe_holdout","scripts/holdout.py","stage")
    stage("validate_cost","scripts/holdout.py","report",gpu=False)
    stage("reference3553","scripts/extend_reference.py","--extend","full")


if __name__ == "__main__":
    main()
