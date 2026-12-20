"""Build a locked, label-free development schedule from completed frozen interaction."""
import argparse
from pathlib import Path

import numpy as np

from async_stm.benchmarks.alfworld.online import sample
from async_stm.client.action_stm import chunks
from async_stm.sim.schedule import compile_plan, digest, dump_csv, get_costs, read_csv
from async_stm.sim.store import read, verify


def calibration(folder, train):
    probes = folder/"probes"
    if not (probes/"verified.txt").exists():
        raise ValueError("awaiting weight verification")
    records, updates, trace = [], [], []
    for i, row in enumerate(train):
        filename = f"{i:04}.json"
        r = read(folder/filename)
        if any(r[k] != v for k, v in row.items()):
            raise ValueError("wrong reference")
        records.append(r)
        update_ms = 0.
        if chunks(r):
            u = read(probes/filename)
            if u["game"] != r["game"] or u["decoded_norm"] <= 0:
                raise ValueError("invalid calibration")
            update_ms = u["train_ms"] + u["pack_ms"]
            updates.append(dict(game=r["game"], targets=u["targets"], blocks=len(u["blocks"]),
                                steps=2, rank=16, replay_tokens=u["replay_tokens"],
                                train_ms=u["train_ms"], pack_ms=u["pack_ms"], update_ms=update_ms))
        trace.append(dict(game=r["game"], task=r["task"], prefill_tokens=r["prefill_tokens"],
                          decode_tokens=r["decode_tokens"], update_ms_fast=update_ms,
                          update_ms_mid=2*update_ms, update_ms_slow=4*update_ms))

    def speed(stage):
        return 1000*sum(r[stage+"_tokens"] for r in records)/sum(r[stage+"_ms"] for r in records)
    profiles = [dict(agent=i, tier=tier, prefill_tps=speed("prefill")/scale,
                     decode_tps=speed("decode")/scale, update_factor=scale,
                     origin="measured_reference" if scale == 1 else "assumed")
                for i, (tier, scale) in enumerate([("fast", 1), ("fast", 1), ("mid", 2),
                                                  ("mid", 2), ("slow", 4)], 1)]
    buckets = []
    for lo, hi in [(0, 512), (512, 1024), (1024, 2048), (2048, 4096)]:
        steps = [s for r in records for s in r["steps"] if lo < len(s["prefix"]) <= hi]
        for phase in ["prefill", "decode"]:
            tps = [s[phase+"_tokens"]*1000/s[phase+"_ms"] for s in steps if s[phase+"_ms"]]
            if tps:
                buckets.append(dict(lo_exclusive=lo, hi=hi, phase=phase, count=len(tps),
                                    median_tps=np.median(tps), p90_tps=np.percentile(tps, 90)))
    return profiles, trace, updates, buckets


def build(data, out):
    folder = data/"constrained"
    ids = read_csv(data/"ids.csv")
    train = sample(ids, "train", 5, 0)
    dev = sample(ids, "valid_seen", 2, 0)
    if len({r["game"] for r in train+dev}) != len(train+dev):
        raise ValueError("overlap")
    profiles, trace, updates, buckets = calibration(folder, train)
    rows, meta = compile_plan(*get_costs(train, trace, profiles), seed=0)
    tables = dict(train_ids=train, eval_ids=dev, profiles=profiles, reference=trace,
                  update_calibration=updates, timing_buckets=buckets, schedule=rows)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = out/(name+".csv")
        tmp = path.with_suffix(".tmp")
        dump_csv(tmp, table)
        if path.exists() and digest(path) != digest(tmp):
            raise RuntimeError("clock already locked")
        tmp.replace(path)
    meta.update(mode="dev30", input_hashes={k:digest(out/(k+".csv")) for k in tables},
                frozen_manifest=digest(folder/"run_manifest.json"),
                source=digest(__file__), probe=digest("scripts/probe.py"))
    verify(out/"manifest.json", meta)
    print("profiles", profiles, "quotas", meta["quotas"], "budget", meta["budget_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("outputs/dec19"))
    parser.add_argument("--out", type=Path, default=Path("outputs/dec20/clock"))
    args = parser.parse_args()
    build(args.data, args.out)
