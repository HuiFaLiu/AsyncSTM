"""Measure the next 30 train episodes separately, without repeating calibration probes."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from async_stm.benchmarks.alfworld.online import NAMES
from async_stm.client.action_stm import chunks
from async_stm.sim.schedule import cost_ms, digest, dump_csv, read_csv
from async_stm.sim.store import dump, read, verify


def features(r):
    blocks = chunks(r)
    replay = 2*sum(len(r["steps"][i]["prefix"])+len(r["steps"][i]["action_ids"])-1
                   for b in blocks for i in sorted({i for i,_ in b}))
    return dict(replay_tokens=replay, targets=sum(map(len,blocks)), blocks=len(blocks))


def estimate(rows, feats):
    """Prespecified nearest three neighbors, standardized log distance, exact match first."""
    if feats["targets"] == 0:
        return 0., False
    x = np.log1p([[float(r[k]) for k in feats] for r in rows])
    y = np.log1p(list(feats.values()))
    dist = np.linalg.norm((x-y)/np.maximum(x.std(0), 1e-8),axis=1)
    inds = np.argsort(dist, kind="stable")[:3]
    times = np.array([float(r["update_ms"]) for r in rows])
    outside = bool(((y < x.min(0)) | (y > x.max(0))).any())
    if dist.min() == 0:
        return float(times[dist==0].mean()), outside
    return float(np.average(times[inds],weights=1/dist[inds])), outside


def check_calibration(folder):
    table = read_csv(folder/"clock/update_calibration.csv")
    by_game = {x["game"]:x for x in table}
    for i in range(30):
        record = read(Path("outputs/dec19/constrained")/f"{i:04}.json")
        if chunks(record):
            feat = features(record)
            if any(int(by_game[record["game"]][k]) != v for k,v in feat.items()):
                raise ValueError("replay feature mismatch")
    return table


def stage(root):
    ref, out = root/"ref60", root/"holdout"
    meta = read(ref/"run_manifest.json")
    if len(meta["order"]) != 60:
        raise ValueError("wrong holdout size")
    verify(out/"run_manifest.json", dict(meta, order=meta["order"][30:], per_class=5,
                                        offset=30, parent_sha=digest(ref/"run_manifest.json")))
    for i in range(30,60):
        path = ref/f"{i:04}.json"
        r = read(path)
        if r["game"] != meta["order"][i] or r["split"] != "train":
            raise ValueError("holdout mismatch")
        verify(out/path.name,r)
    os.execv(sys.executable,[sys.executable,"-u","scripts/probe.py",str(out)])


def summarize(items):
    pred = np.array([r["pred_ms"] for r in items])
    actual = np.array([r["observed_ms"] for r in items])
    diff = abs(pred-actual)
    return dict(n=len(items), updated=sum(r["trained"] for r in items),
                extrapolated=sum(r["outside"] for r in items),
                median_abs_ms=float(np.median(diff)),
                p90_relative=float(np.percentile(diff/actual,90)),
                spearman=float(spearmanr(pred,actual).statistic))


def report(root):
    folder = root/"holdout"
    if not (folder/"probes/verified.txt").exists():
        raise RuntimeError("missing verification")
    profile = read_csv(root/"clock/profiles.csv")[0]
    table = check_calibration(root)
    rows = []
    for path in sorted(folder.glob("[0-9]*.json")):
        r = read(path)
        feat = features(r)
        u, outside = estimate(table, feat)
        measured = 0.
        if feat["targets"]:
            probe = read(folder/"probes"/path.name)
            if probe["game"] != r["game"] or probe["replay_tokens"] != feat["replay_tokens"]:
                raise ValueError("bad measurement")
            measured = probe["train_ms"] + probe["pack_ms"]
        rows.append(dict(game=r["game"], task=r["task"], **feat, trained=bool(feat["targets"]),
                         outside=outside, u_est=u, u_measured=measured,
                         pred_ms=cost_ms(r["prefill_tokens"], r["decode_tokens"], u, profile),
                         observed_ms=r["prefill_ms"]+r["decode_ms"]+measured,
                         wall_ms=r["wall_s"]*1000+measured))
    if len(rows) != 30:
        raise ValueError("incomplete holdout")
    stats = {"all":summarize(rows)}
    for task in NAMES:
        stats[task] = summarize([r for r in rows if r["task"]==task])
    dump_csv(folder/"duration.csv",rows)
    dump(folder/"validation.json",stats)
    print(stats,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["stage","report","check"])
    args = p.parse_args()
    root = Path("outputs/dec20")
    if args.mode == "stage":
        stage(root)
    elif args.mode == "report":
        report(root)
    else:
        print(len(check_calibration(root)), "calibration rows verified")
