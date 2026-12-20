"""Post-hoc trajectory and timing diagnostics. Never imported by training code."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from audit_run import load_run, require
from async_stm.sim.schedule import dump_csv, read_csv
from async_stm.sim.store import dump, read


def trajectory(root, spec, ev):
    return read(root/spec/"sealed"/f'A{ev["agent"]}-{ev["seq"]}.json')["trace"]


def first_divergence(x,y):
    """One-based first action difference; identical sequences give None."""
    if x["initial"] != y["initial"]:
        raise ValueError("different initial observations")
    left,right = x["steps"],y["steps"]
    for i,(a,b) in enumerate(zip(left,right),1):
        if a["prefix"] != b["prefix"]:
            raise ValueError("different visible history before first divergence")
        if a["generated"] != b["generated"]:
            return i
        if a["feedback"] != b["feedback"]:
            raise ValueError("environment drift")
    if len(left) != len(right) or x["success"] != y["success"]:
        raise ValueError("inconsistent termination under identical actions")
    return None


def analyze(root,spec,comparison):
    events, commits, cuts = load_run(root,spec)
    if comparison == "reference":
        folder = Path("outputs/dec19/constrained")
        old = {g:folder/f"{i:04}.json" for i,g in
               enumerate(read(folder/"run_manifest.json")["order"])}
    else:
        baseline, _, _ = load_run(root,comparison)
        old = {e["game"]:e for e in baseline}
    require(set(old)=={e["game"] for e in events}, "unpaired tasks")
    p = read_csv(root/"clock/profiles.csv")[0]
    rows = []
    for e in events:
        key = e["game"]
        ref = read(old[key]) if comparison=="reference" else trajectory(root,comparison,old[key])
        cur = trajectory(root,spec,e)
        divergence = first_divergence(ref,cur)
        pred = 1000*(e["prefill_tokens"]/float(p["prefill_tps"])+
                     e["decode_tokens"]/float(p["decode_tps"]))
        obs = e["prefill_ms"]+e["decode_ms"]
        rows.append(dict(game=key, task=e["task"], agent=e["agent"], base=e["base"],
                         observed_ms=obs, pred_ms=pred, deviation=(pred-obs)/obs,
                         first_different_action=divergence, before=ref["success"],
                         after=cur["success"], delta=int(cur["success"])-int(ref["success"])))
    def throughput(k):
        return 1000*sum(e[k+"_tokens"] for e in events)/sum(e[k+"_ms"] for e in events)
    pred = np.array([r["pred_ms"] for r in rows])
    obs = np.array([r["observed_ms"] for r in rows])
    result = dict(run=spec, comparison=comparison, n=len(rows), prefill_tps=throughput("prefill"),
                  decode_tps=throughput("decode"), observed_s=obs.sum()/1000,
                  predicted_s=pred.sum()/1000, error_pct=100*(pred.sum()/obs.sum()-1),
                  median_abs_ms=float(np.median(abs(pred-obs))),
                  p90_abs_relative=float(np.percentile(abs(pred-obs)/obs,90)),
                  spearman=float(spearmanr(pred,obs).statistic),
                  gain=sum(r["delta"]==1 for r in rows), loss=sum(r["delta"]==-1 for r in rows),
                  tied=sum(r["delta"]==0 for r in rows),
                  changed=sum(bool(r["first_different_action"]) for r in rows),
                  version0_changed=sum(bool(r["first_different_action"]) and r["base"]==0 for r in rows),
                  nonzero_start=sum(r["base"]>0 for r in rows),
                  cross_latest=sum(r["base"]>0 and r["agent"]!=commits[r["base"]-1]["members"][0]["agent"]
                                   for r in rows))
    stem = root/spec/("vs_"+comparison)
    dump_csv(stem.with_suffix(".csv"),rows)
    dump(stem.with_suffix(".json"),result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+")
    parser.add_argument("--root",type=Path,default=Path("outputs/dec20"))
    parser.add_argument("--comparison",choices=["F-frozen","D-frozen","reference"],
                        default="reference")
    args = parser.parse_args()
    for spec in args.runs:
        print(analyze(args.root,spec,args.comparison))
