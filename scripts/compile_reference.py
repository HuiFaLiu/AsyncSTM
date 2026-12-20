"""Prepare full F/D input artifacts only after a complete independent reference and cost check."""
import argparse
from pathlib import Path

from holdout import check_calibration, estimate, features
from audit_run import load_run
from async_stm.benchmarks.alfworld.online import sample
from async_stm.sim.schedule import compile_plan, digest, dump_csv, get_costs, read_csv
from async_stm.sim.store import read, verify


def project(rows, reference, table, profiles):
    trace, extrapolated, trained = [], 0, 0
    for i, row in enumerate(rows):
        path = reference/f"{i:04}.json"
        r = read(path)
        if r["split"] != "train" or any(r[k] != v for k,v in row.items()):
            raise ValueError(f"unexpected reference game {i}")
        if any(r[k] != sum(s[k] for s in r["steps"]) for k in ("prefill_tokens","decode_tokens")):
            raise ValueError(f"invalid accounting {i}")
        feat = features(r)
        u, outside = estimate(table, feat)
        extrapolated += outside
        trained += (feat["targets"] > 0)
        trace.append(dict(game=r["game"], task=r["task"], prefill_tokens=r["prefill_tokens"],
                          decode_tokens=r["decode_tokens"],
                          **{"update_ms_"+p["tier"]:u*float(p["update_factor"]) for p in profiles}))
    return trace, dict(estimated_updates=trained, outside_range=extrapolated)


def refit_rates(profiles, events):
    """Time the actual residual path on development games, without using their outcomes."""
    if not events or any(e["method"]!="frozen" or e["base"]!=0 or e["valid"] for e in events):
        raise ValueError("need frozen residual-path telemetry")
    rates = {}
    for phase in ("prefill","decode"):
        total = sum(e[phase+"_ms"] for e in events)
        if total <= 0:
            raise ValueError("unmeasured phase")
        rates[phase+"_tps"] = 1000*sum(e[phase+"_tokens"] for e in events)/total
    result = []
    for p in profiles:
        multiplier = {"fast":1,"mid":2,"slow":4}[p["tier"]]
        origin = "F-frozen_zero_residual" if multiplier==1 else "assumed_from_zero_residual"
        result.append(dict(p, origin=origin, **{k:v/multiplier for k,v in rates.items()}))
    return result


def build(root, seed):
    ref = root/"reference3553"
    manifest = read(ref/"run_manifest.json")
    ids = Path("outputs/dec19/ids.csv")
    rows = sample(read_csv(ids), "train", 0, 0)
    if (manifest["split"] != "train" or len(rows)!=3553 or manifest["seed"]!=0 or
            manifest["order"] != [r["game"] for r in rows] or
            manifest["sha256"][str(ids)] != digest(ids)):
        raise ValueError("invalid reference manifest")
    if len(list(ref.glob("[0-9][0-9][0-9][0-9].json"))) != len(rows):
        raise ValueError("reference incomplete, no proxy filling")
    holdout = root/"holdout/validation.json"
    if read(holdout)["all"]["n"] != 30:
        raise ValueError("verify holdout first")
    table = check_calibration(root)
    frozen, _, _ = load_run(root, "F-frozen")
    if {r["game"] for r in frozen} != {r["game"] for r in rows[:30]} or len(frozen)!=30:
        raise ValueError("mismatched calibration panel")
    profiles = refit_rates(read_csv(root/"clock/profiles.csv"), frozen)
    trace, stats = project(rows, ref, table, profiles)
    plan, meta = compile_plan(*get_costs(rows,trace,profiles),seed=seed)
    out = root/f"train3553_seed{seed}"/"clock"
    out.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name, values in dict(train_ids=rows, profiles=profiles, reference=trace,
                             schedule=plan, update_calibration=table).items():
        path = out/(name+".csv")
        temp = path.with_suffix(".tmp")
        dump_csv(temp,values)
        if path.exists() and digest(path) != digest(temp):
            raise ValueError("existing plan differs")
        hashes[name] = digest(temp)
        temp.replace(path)
    meta.update(mode="dev_full_reference_refit_assumed_tiers", input_hashes=hashes,
                rate_source=digest(root/"F-frozen/episodes.jsonl"),
                holdout_scope="bare-base inference and updates, residual-path rates unvalidated",
                reference_manifest=digest(ref/"run_manifest.json"), holdout=digest(holdout),
                reference_seed=0, source=digest(__file__), estimator=digest("scripts/holdout.py"),
                **stats)
    verify(out/"manifest.json",meta)
    print(out, meta["budget_ms"], meta["actual_ref_end_ms"], stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=Path,default=Path("outputs/dec20"))
    args = p.parse_args()
    build(args.root,args.seed)
