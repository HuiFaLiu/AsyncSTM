"""Prepare full F/D input artifacts only after a complete independent reference and cost check."""
import argparse
from pathlib import Path

from audit_run import load_run
from holdout import check_calibration, estimate, features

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


def load_calibration_csv(path):
    """Load and validate an explicit update-time calibration CSV."""
    rows = read_csv(path)
    required = ("game", "replay_tokens", "targets", "blocks", "update_ms")
    if not rows or any(any(k not in r for k in required) for r in rows):
        raise ValueError(f"invalid calibration csv schema: {path}")
    seen = set()
    for r in rows:
        g = r["game"]
        if not g or g in seen:
            raise ValueError(f"duplicate or empty calibration game: {g}")
        seen.add(g)
        vals = [float(r[k]) for k in required[1:]]
        if any(v < 0 or v != v or v in (float("inf"), float("-inf")) for v in vals):
            raise ValueError(f"invalid calibration numeric values for {g}")
    return rows


def explicit_rates(profiles, prefill_tps, decode_tps, label="measured_residual_branch"):
    """Assign explicit fast-tier throughput and keep mid/slow tiers as 2x/4x assumptions."""
    if min(prefill_tps, decode_tps) <= 0:
        raise ValueError("throughput must be positive")
    rates = dict(prefill_tps=float(prefill_tps), decode_tps=float(decode_tps))
    result = []
    for p in profiles:
        multiplier = {"fast": 1, "mid": 2, "slow": 4}[p["tier"]]
        origin = label if multiplier == 1 else f"assumed_from_{label}"
        result.append(dict(p, origin=origin, **{k: v / multiplier for k, v in rates.items()}))
    return result


def build(root, seed, cal_csv=None, prefill_tps=None, decode_tps=None,
          rate_label="measured_residual_branch", rate_source=None, out_root=None):
    if (prefill_tps is None) != (decode_tps is None):
        raise ValueError("pass both --prefill-tps and --decode-tps together")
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
    if cal_csv is not None:
        table = load_calibration_csv(cal_csv)
        cal_origin = dict(cal_csv=str(cal_csv), cal_csv_sha256=digest(cal_csv), cal_rows=len(table))
    else:
        table = check_calibration(root)
        cal_origin = dict(cal_csv=str(root/"clock/update_calibration.csv"), cal_rows=len(table))
    base_profiles = read_csv(root/"clock/profiles.csv")
    if prefill_tps is not None:
        profiles = explicit_rates(base_profiles, prefill_tps, decode_tps, label=rate_label)
        rate_origin = dict(
            rate_source=digest(rate_source) if rate_source is not None else rate_label,
            rate_source_path=str(rate_source) if rate_source is not None else None,
            rate_label=rate_label,
            fast_prefill_tps=float(prefill_tps),
            fast_decode_tps=float(decode_tps),
            mode="dev_full_reference_cal01_residual_branch_assumed_tiers",
            holdout_scope="expanded 44-row updates + measured DownProjSTM branch; mid/slow assumed",
        )
    else:
        frozen, _, _ = load_run(root, "F-frozen")
        if {r["game"] for r in frozen} != {r["game"] for r in rows[:30]} or len(frozen)!=30:
            raise ValueError("mismatched calibration panel")
        profiles = refit_rates(base_profiles, frozen)
        rate_origin = dict(
            rate_source=digest(root/"F-frozen/episodes.jsonl"),
            mode="dev_full_reference_refit_assumed_tiers",
            holdout_scope="bare-base inference and updates, residual-path rates unvalidated",
        )
    trace, stats = project(rows, ref, table, profiles)
    plan, meta = compile_plan(*get_costs(rows,trace,profiles),seed=seed)
    target_root = out_root if out_root is not None else root
    out = target_root/f"train3553_seed{seed}"/"clock"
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
    meta.update(input_hashes=hashes,
                reference_manifest=digest(ref/"run_manifest.json"), holdout=digest(holdout),
                reference_seed=0, source=digest(__file__), estimator=digest("scripts/holdout.py"),
                **cal_origin, **rate_origin, **stats)
    verify(out/"manifest.json",meta)
    print(out, meta["budget_ms"], meta["actual_ref_end_ms"], stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=Path,default=Path("outputs/dec20"))
    p.add_argument("--out-root",type=Path,default=None)
    p.add_argument("--cal-csv",type=Path,default=None)
    p.add_argument("--prefill-tps",type=float,default=None)
    p.add_argument("--decode-tps",type=float,default=None)
    p.add_argument("--rate-label",default="measured_residual_branch")
    p.add_argument("--rate-source",type=Path,default=None)
    args = p.parse_args()
    build(args.root, args.seed, cal_csv=args.cal_csv, prefill_tps=args.prefill_tps,
          decode_tps=args.decode_tps, rate_label=args.rate_label,
          rate_source=args.rate_source, out_root=args.out_root)
