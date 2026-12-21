"""CAL-01: Expand isolated update-time calibration and verify DownProjSTM branch throughput.

Strictly reads train games from outputs/dec20/reference3553 (never valid_seen/valid_unseen)
and writes all outputs to a dedicated directory (default outputs/dec21/cal01).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from holdout import estimate, features
from probe import checksum, elapsed

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm as stm
from async_stm.sim.schedule import digest, dump_csv, read_csv
from async_stm.sim.store import dump, read


def select_update_games(ref_dir, old_cal_rows, holdout_csv, max_extra=28):
    """Pick winning train games spanning the global envelope of replay_tokens/targets/blocks."""
    old_games = {r["game"] for r in old_cal_rows}
    holdout_wins = {r["game"] for r in read_csv(holdout_csv) if r["trained"] == "True"}
    wins = []
    for i in range(3553):
        r = read(ref_dir / f"{i:04}.json")
        if r["split"] != "train":
            raise ValueError(f"unexpected split in reference: {r['split']}")
        if not r["success"]:
            continue
        feat = features(r)
        if feat["targets"] == 0:
            continue
        wins.append(dict(idx=i, game=r["game"], task=r["task"], **feat))

    by_game = {w["game"]: w for w in wins}
    chosen = []
    seen = set()

    def add(item, reason):
        if item["game"] in seen:
            return
        seen.add(item["game"])
        chosen.append(dict(item, reason=reason))

    # 1) Global extrema across ALL 1,224 wins (guarantees zero envelope extrapolation).
    for key in ("replay_tokens", "targets", "blocks"):
        add(min(wins, key=lambda x: (x[key], x["idx"])), f"min_{key}")
        add(max(wins, key=lambda x: (x[key], -x["idx"])), f"max_{key}")

    # 2) Cover every distinct block count >= 4 (not represented in original 15 rows).
    for b in sorted({w["blocks"] for w in wins if w["blocks"] >= 4}):
        group = sorted((w for w in wins if w["blocks"] == b), key=lambda x: x["replay_tokens"])
        add(group[0], f"blocks_{b}_low")
        if len(group) > 1:
            add(group[-1], f"blocks_{b}_high")

    # 3) Cover Pick2 wins (0 in original 15 rows) at short, median, and long replay lengths.
    pick2 = sorted((w for w in wins if w["task"] == "Pick2"), key=lambda x: x["replay_tokens"])
    for q_name, frac in (("p0", 0.0), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p100", 1.0)):
        idx = min(len(pick2) - 1, int(round(frac * (len(pick2) - 1))))
        add(pick2[idx], f"pick2_{q_name}")

    # 4) Cover short targets (< 29) and dense replay quantiles outside the old table.
    short = sorted((w for w in wins if w["targets"] < 29), key=lambda x: x["targets"])
    if short:
        for frac in (0.0, 0.35, 0.7, 1.0):
            idx = min(len(short) - 1, int(round(frac * (len(short) - 1))))
            add(short[idx], "short_targets")

    # 5) Fill up to max_extra with replay_tokens quantiles (preferring games not in old/holdout).
    fresh = sorted(
        (w for w in wins if w["game"] not in old_games and w["game"] not in holdout_wins),
        key=lambda x: x["replay_tokens"],
    )
    if fresh:
        for frac in np.linspace(0.02, 0.98, max_extra):
            if len(chosen) >= max_extra:
                break
            idx = min(len(fresh) - 1, int(round(frac * (len(fresh) - 1))))
            add(fresh[idx], "replay_quantile")

    # Also pick 3 original calibration games (short/mid/long) purely for cross-day drift check.
    old_sorted = sorted(old_cal_rows, key=lambda r: int(r["replay_tokens"]))
    recheck = []
    for pos in (0, len(old_sorted) // 2, len(old_sorted) - 1):
        g = old_sorted[pos]["game"]
        recheck.append(dict(by_game[g], reason="recheck_old_cal"))

    return wins, chosen, recheck


def select_infer_games(ref_dir):
    """Pick 12 train games (2 per class: 1 median win + 1 longer episode) for branch timing."""
    by_task = {}
    for i in range(3553):
        r = read(ref_dir / f"{i:04}.json")
        by_task.setdefault(r["task"], []).append((i, r["game"], r["success"], r["prefill_tokens"]))
    picked = []
    for task in online.NAMES:
        items = by_task[task]
        wins = sorted((x for x in items if x[2]), key=lambda x: x[3])
        fails = sorted((x for x in items if not x[2]), key=lambda x: x[3])
        if wins:
            picked.append((wins[len(wins) // 2][0], task, "win_med"))
        if fails:
            picked.append((fails[len(fails) // 2][0], task, "fail_med"))
    return picked


def run_isolated_update(model, tok, heads, record, seed):
    if any(tok.decode(s["action_ids"]) != s["raw"] for s in record["steps"] if s["action_ids"]):
        raise ValueError(f"action round-trip mismatch: {record['game']}")
    stm.pull(heads)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    delta, stats = stm.update(model, heads, record)
    train_ms = elapsed(t0)
    pack_ms = 0.0
    comp = dict(bytes=0, rel_error=0.0, decoded_norm=0.0)
    sample_state = None
    if delta is not None:
        t1 = time.perf_counter()
        packet = stm.pack(delta, online.seed_for(seed, record["game"], "svd"))
        pack_ms = elapsed(t1)
        comp = stm.compression_stats(delta, packet)
        sample_state = {k: 0.5 * v for k, v in stm.decode(packet, model.device).items()}
    peak = torch.cuda.max_memory_allocated()
    stm.pull(heads)
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError("gradient leaked onto frozen base")
    feat = features(record)
    return (
        dict(
            game=record["game"],
            task=record["task"],
            **feat,
            steps=2,
            rank=16,
            train_ms=train_ms,
            pack_ms=pack_ms,
            update_ms=train_ms + pack_ms,
            rel_error=comp["rel_error"],
            decoded_norm=comp["decoded_norm"],
            peak_bytes=peak,
        ),
        sample_state,
    )


def summarize_rates(rows, label):
    pt = sum(r["prefill_tokens"] for r in rows)
    dt = sum(r["decode_tokens"] for r in rows)
    pm = sum(r["prefill_ms"] for r in rows)
    dm = sum(r["decode_ms"] for r in rows)
    return dict(
        label=label,
        n=len(rows),
        prefill_tokens=pt,
        decode_tokens=dt,
        prefill_tps=1000.0 * pt / pm,
        decode_tps=1000.0 * dt / dm,
        total_ms=pm + dm,
    )


def eval_table_against_wins(table, wins):
    outside = 0
    for w in wins:
        feat = dict(replay_tokens=w["replay_tokens"], targets=w["targets"], blocks=w["blocks"])
        _, is_out = estimate(table, feat)
        outside += int(is_out)
    return outside


def eval_table_on_holdout(table, holdout_rows):
    preds, obs, outs = [], [], 0
    for r in holdout_rows:
        if r["trained"] != "True":
            continue
        feat = dict(
            replay_tokens=int(r["replay_tokens"]),
            targets=int(r["targets"]),
            blocks=int(r["blocks"]),
        )
        u, is_out = estimate(table, feat)
        preds.append(u)
        obs.append(float(r["u_measured"]))
        outs += int(is_out)
    preds, obs = np.array(preds), np.array(obs)
    err = np.abs(preds - obs)
    return dict(
        n=len(obs),
        outside=outs,
        pred_s=float(preds.sum() / 1000.0),
        obs_s=float(obs.sum() / 1000.0),
        bias_pct=float(100.0 * (preds.sum() / obs.sum() - 1.0)),
        median_abs_ms=float(np.median(err)),
        p90_relative=float(np.percentile(err / obs, 90)),
    )


def eval_loo(table):
    preds, obs = [], []
    for i, target in enumerate(table):
        others = [r for j, r in enumerate(table) if j != i]
        feat = dict(
            replay_tokens=int(target["replay_tokens"]),
            targets=int(target["targets"]),
            blocks=int(target["blocks"]),
        )
        u, _ = estimate(others, feat)
        preds.append(u)
        obs.append(float(target["update_ms"]))
    preds, obs = np.array(preds), np.array(obs)
    err = np.abs(preds - obs)
    return dict(
        n=len(obs),
        bias_pct=float(100.0 * (preds.sum() / obs.sum() - 1.0)),
        median_abs_ms=float(np.median(err)),
        p90_relative=float(np.percentile(err / obs, 90)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-dir", type=Path, default=Path("outputs/dec20/reference3553"))
    p.add_argument(
        "--old-cal", type=Path, default=Path("outputs/dec20/clock/update_calibration.csv")
    )
    p.add_argument("--holdout", type=Path, default=Path("outputs/dec20/holdout/duration.csv"))
    p.add_argument("--ids", type=Path, default=Path("outputs/dec19/ids.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/dec21/cal01"))
    p.add_argument("--max-extra", type=int, default=28)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    old_cal = read_csv(args.old_cal)
    holdout_rows = read_csv(args.holdout)
    wins, chosen, recheck = select_update_games(
        args.ref_dir, old_cal, args.holdout, max_extra=args.max_extra
    )
    infer_picks = select_infer_games(args.ref_dir)

    print(
        f"wins={len(wins)}, chosen_extra={len(chosen)}, recheck_old={len(recheck)}, "
        f"infer_picks={len(infer_picks)}",
        flush=True,
    )
    print(
        "chosen bounds:",
        {
            k: (min(x[k] for x in chosen), max(x[k] for x in chosen))
            for k in ("replay_tokens", "targets", "blocks")
        },
        flush=True,
    )
    print(
        "all wins bounds:",
        {
            k: (min(x[k] for x in wins), max(x[k] for x in wins))
            for k in ("replay_tokens", "targets", "blocks")
        },
        flush=True,
    )
    if args.dry_run:
        for item in chosen:
            print(" ", item["idx"], item["task"], item["reason"], item["replay_tokens"],
                  item["targets"], item["blocks"])
        return

    args.out.mkdir(parents=True, exist_ok=True)
    model, tok = online.load_model()
    base_params = list(model.parameters())
    before = checksum(base_params)
    heads = stm.install(model)

    # Warmup generation & tiny warmup update (discarded).
    online.generate(model, tok.encode("Hello"), {tok.eos_token_id})
    warm_rec = read(args.ref_dir / f"{recheck[0]['idx']:04}.json")
    run_isolated_update(model, tok, heads, warm_rec, args.seed)
    print("warmup done, base_hash:", before[:16], flush=True)

    # 1) Cross-day recheck on 3 original calibration games.
    old_by_game = {r["game"]: float(r["update_ms"]) for r in old_cal}
    recheck_results = []
    for item in recheck:
        rec = read(args.ref_dir / f"{item['idx']:04}.json")
        res, _ = run_isolated_update(model, tok, heads, rec, args.seed)
        old_ms = old_by_game[item["game"]]
        res.update(old_update_ms=old_ms, ratio=res["update_ms"] / old_ms, reason=item["reason"])
        recheck_results.append(res)
        print(
            f"recheck {item['task']} targets={res['targets']} "
            f"old={old_ms:.1f}ms new={res['update_ms']:.1f}ms ratio={res['ratio']:.3f}",
            flush=True,
        )

    # 2) Expanded isolated update probes covering full 3,553-game winning envelope.
    extra_results = []
    nonzero_state = None
    for item in chosen:
        rec = read(args.ref_dir / f"{item['idx']:04}.json")
        res, sample_state = run_isolated_update(model, tok, heads, rec, args.seed)
        res["reason"] = item["reason"]
        res["idx"] = item["idx"]
        extra_results.append(res)
        if nonzero_state is None and sample_state is not None and item["task"] == "Pick":
            nonzero_state = sample_state
        print(
            f"extra {len(extra_results):02d}/{len(chosen)} idx={item['idx']} {item['task']} "
            f"{item['reason']} tok={res['replay_tokens']} tgt={res['targets']} "
            f"blk={res['blocks']} u={res['update_ms']:.1f}ms err={res['rel_error']:.4f}",
            flush=True,
        )

    # Build expanded calibration CSV (keep original 15 + new unique rows measured today).
    cal_fields = [
        "game", "targets", "blocks", "steps", "rank",
        "replay_tokens", "train_ms", "pack_ms", "update_ms",
    ]
    seen_cal = {r["game"] for r in old_cal}
    expanded_rows = [{k: r[k] for k in cal_fields} for r in old_cal]
    fresh_only_rows = []
    for res in extra_results:
        row = {k: res[k] for k in cal_fields}
        fresh_only_rows.append(row)
        if res["game"] not in seen_cal:
            expanded_rows.append(row)
            seen_cal.add(res["game"])

    # Also evaluate without any game that appears in holdout_rows (strict out-of-sample check).
    holdout_games = {r["game"] for r in holdout_rows}
    expanded_no_holdout = [r for r in expanded_rows if r["game"] not in holdout_games]

    old_out = eval_table_against_wins(old_cal, wins)
    fresh_out = eval_table_against_wins(fresh_only_rows, wins)
    exp_out = eval_table_against_wins(expanded_rows, wins)

    # 3) Zero-residual DownProjSTM branch throughput check vs bare-base reference3553.
    ids_by_game = {r["game"]: r for r in read_csv(args.ids) if r["split"] == "train"}
    zero_branch_rows, ref_pair_rows = [], []
    stm.pull(heads)
    for idx, task, tag in infer_picks:
        ref_rec = read(args.ref_dir / f"{idx:04}.json")
        row = ids_by_game[ref_rec["game"]]
        torch.manual_seed(online.seed_for(args.seed, row["game"], "rollout"))
        with torch.inference_mode():
            cur = constrained.episode(model, tok, row, args.seed)
        same_won = cur["success"] == ref_rec["success"]
        zero_branch_rows.append(dict(
            idx=idx, game=row["game"], task=task, tag=tag,
            same_won=same_won,
            prefill_tokens=cur["prefill_tokens"], decode_tokens=cur["decode_tokens"],
            prefill_ms=cur["prefill_ms"], decode_ms=cur["decode_ms"],
            ref_prefill_ms=ref_rec["prefill_ms"], ref_decode_ms=ref_rec["decode_ms"],
            wall_s=cur["wall_s"],
        ))
        ref_pair_rows.append(dict(
            prefill_tokens=ref_rec["prefill_tokens"], decode_tokens=ref_rec["decode_tokens"],
            prefill_ms=ref_rec["prefill_ms"], decode_ms=ref_rec["decode_ms"],
        ))
        print(
            f"zero_branch {task} {tag} same_won={same_won} "
            f"p_tps={1000*cur['prefill_tokens']/cur['prefill_ms']:.1f} "
            f"d_tps={1000*cur['decode_tokens']/cur['decode_ms']:.2f} "
            f"(ref d_tps={1000*ref_rec['decode_tokens']/ref_rec['decode_ms']:.2f})",
            flush=True,
        )

    # 4) Nonzero-residual DownProjSTM branch check on 4 games (same CUDA kernel check).
    nonzero_branch_rows = []
    if nonzero_state is not None:
        stm.pull(heads, nonzero_state)
        for idx, task, tag in infer_picks[:4]:
            ref_rec = read(args.ref_dir / f"{idx:04}.json")
            row = ids_by_game[ref_rec["game"]]
            torch.manual_seed(online.seed_for(args.seed, row["game"], "rollout"))
            with torch.inference_mode():
                cur = constrained.episode(model, tok, row, args.seed)
            nonzero_branch_rows.append(dict(
                idx=idx, game=row["game"], task=task, tag=tag,
                prefill_tokens=cur["prefill_tokens"], decode_tokens=cur["decode_tokens"],
                prefill_ms=cur["prefill_ms"], decode_ms=cur["decode_ms"],
                wall_s=cur["wall_s"],
            ))
            print(
                f"nonzero_branch {task} {tag} "
                f"p_tps={1000*cur['prefill_tokens']/cur['prefill_ms']:.1f} "
                f"d_tps={1000*cur['decode_tokens']/cur['decode_ms']:.2f}",
                flush=True,
            )
    stm.pull(heads)
    after = checksum(base_params)
    if after != before:
        raise RuntimeError("base model mutated during CAL-01")

    dump_csv(args.out / "recheck_old_cal.csv", recheck_results)
    dump_csv(args.out / "extra_update_probes.csv", extra_results)
    dump_csv(args.out / "update_calibration_fresh.csv", fresh_only_rows)
    dump_csv(args.out / "update_calibration_expanded.csv", expanded_rows)
    dump_csv(args.out / "zero_branch_timing.csv", zero_branch_rows)
    if nonzero_branch_rows:
        dump_csv(args.out / "nonzero_branch_timing.csv", nonzero_branch_rows)

    summary = dict(
        model=os.environ["QWEN_DIR"],
        base_hash=before,
        gpu=torch.cuda.get_device_name(),
        seed=args.seed,
        source_sha256=digest(__file__),
        old_cal_sha256=digest(args.old_cal),
        old_cal_rows=len(old_cal),
        fresh_rows=len(fresh_only_rows),
        expanded_rows=len(expanded_rows),
        all_wins=len(wins),
        outside_range=dict(old_15=old_out, fresh_only=fresh_out, expanded=exp_out),
        holdout_eval_dec20_11=dict(
            old_15=eval_table_on_holdout(old_cal, holdout_rows),
            fresh_only=eval_table_on_holdout(
                [r for r in fresh_only_rows if r["game"] not in holdout_games], holdout_rows
            ),
            expanded_no_holdout=eval_table_on_holdout(expanded_no_holdout, holdout_rows),
        ),
        loo_eval=dict(
            old_15=eval_loo(old_cal),
            fresh_only=eval_loo(fresh_only_rows),
            expanded=eval_loo(expanded_rows),
        ),
        recheck_ratio_mean=float(np.mean([r["ratio"] for r in recheck_results])),
        recheck_ratio_range=[
            float(min(r["ratio"] for r in recheck_results)),
            float(max(r["ratio"] for r in recheck_results)),
        ],
        rates=dict(
            zero_branch_12=summarize_rates(zero_branch_rows, "zero_branch_12"),
            ref_bare_same_12=summarize_rates(ref_pair_rows, "ref_bare_same_12"),
            nonzero_branch_4=summarize_rates(nonzero_branch_rows, "nonzero_branch_4")
            if nonzero_branch_rows else None,
        ),
    )
    dump(args.out / "summary.json", summary)
    print("SUMMARY:", summary, flush=True)


if __name__ == "__main__":
    main()
