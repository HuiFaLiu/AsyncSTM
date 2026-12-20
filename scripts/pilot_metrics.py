"""Aggregate all real engineering trials, retaining incomplete/missing as errors."""
import json
from pathlib import Path
from statistics import median

from async_stm.benchmarks.alfworld.online import NAMES
from async_stm.client.action_stm import chunks
from async_stm.sim.schedule import dump_csv
from async_stm.sim.store import dump, read


def summary(rows):
    steps = [s for r in rows for s in r["steps"]]
    return dict(n=len(rows), wins=sum(r["success"] for r in rows),
                actions=len(steps), legal=sum(s["legal"] for s in steps),
                accepted=sum(s["accepted"] for s in steps),
                targets=sum(len(b) for r in rows for b in chunks(r)),
                truncated=sum(bool(s["dropped"]) for s in steps),
                **{k:sum(r[k] for r in rows) for k in
                   ("prefill_tokens", "decode_tokens", "prefill_ms", "decode_ms", "wall_s")})


def compare(left, right):
    if [r["game"] for r in left] != [r["game"] for r in right]:
        raise ValueError("unpaired")
    return dict(gain=sum(not x["success"] and y["success"] for x,y in zip(left, right)),
                loss=sum(x["success"] and not y["success"] for x,y in zip(left, right)),
                tie=sum(x["success"] == y["success"] for x,y in zip(left, right)))


def probes(path, records):
    if not (path/"verified.txt").exists():
        return None
    data = []
    for i, record in enumerate(records):
        if not chunks(record):
            continue
        p = read(path/f"{i:04}.json")
        assert p["game"] == record["game"]
        data.append(dict(p, ce_before=p["loss"][0], ce_step1=p["loss"][1]))
    ce = {k: sum(p[k]*p["targets"] for p in data)/sum(p["targets"] for p in data)
          for k in ["ce_before", "ce_step1", "ce_full", "ce_decoded"]}
    return dict(n=len(data), weighted_ce=ce,
                lower=sum(p["ce_decoded"] < p["ce_before"] for p in data),
                min_logit_max=min(p["logit_max"] for p in data),
                peak_bytes=max(p["peak_bytes"] for p in data),
                packet_sizes=sorted({p["bytes"] for p in data}),
                **{k:[f(p[k] for p in data) for f in (min, median, max)]
                   for k in ["train_ms", "pack_ms", "norm", "rel_error", "logit_max"]})


if __name__ == "__main__":
    base = Path("outputs/dec19")
    out = Path("outputs/dec20")
    out.mkdir(exist_ok=True, parents=True)
    methods, stats, by_task = [], {}, []
    for name in ("pilot", "constrained"):
        folder = base/name
        records = [read(folder/f"{i:04}.json") for i in range(30)]
        methods.append(records)
        stats[name] = dict(summary(records), probes=probes(folder/"probes", records))
    for t in NAMES:
        pair = [[r for r in m if r["task"] == t] for m in methods]
        by_task.append(dict(task=t, pilot=summary(pair[0])["wins"],
                            constrained=summary(pair[1])["wins"], **compare(*pair)))
    stats["paired"] = compare(*methods)
    print(json.dumps(stats, indent=2))
    dump(out/"pilot_metrics.json", stats)
    dump_csv(out/"pilot_by_task.csv", by_task)
