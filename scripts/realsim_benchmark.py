"""Run the full 2026-12-18 realistic async FL-Agent simulation suite on real 7B ALFWorld traces.

Uses ONLY audited outputs/dec20/reference3553/ train records (never valid_seen / valid_unseen).
Produces complete JSON summaries and event logs for all five scenarios plus Sync and equal-split
baselines and KV-Cache / TTT sensitivity checks.
"""
import argparse
import json
from pathlib import Path

from async_stm.sim.realistic import DEFAULT_TIERS, SimConfig, simulate_realistic


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def load_real_traces(ref_dir, count=3553):
    """Extract per-game token, step, LCP KV-Cache reuse, and replay stats from reference3553."""
    ref_dir = Path(ref_dir)
    games = []
    for i in range(count):
        r = json.loads((ref_dir / f"{i:04}.json").read_text())
        if r["split"] != "train":
            raise ValueError(f"unexpected split {r['split']} at {i}")
        steps = r["steps"]
        prefill_full = sum(len(s["prefix"]) for s in steps)
        # True longest-common-prefix reuse across consecutive turns in the same episode.
        prefill_kv = 0
        prev_full = []
        for s in steps:
            pref = s["prefix"]
            shared = lcp_len(prev_full, pref) if prev_full else 0
            prefill_kv += max(1, len(pref) - shared)
            prev_full = pref + s["generated"]
        decode_tok = sum(s["decode_tokens"] for s in steps)
        action_tok = sum(len(s["action_ids"]) for s in steps)
        replay_tok = 2 * sum(
            len(s["prefix"]) + len(s["action_ids"]) - 1 for s in steps if s["action_ids"]
        )
        games.append(dict(
            idx=i,
            game=r["game"],
            task=r["task"],
            success=bool(r["success"]),
            num_steps=len(steps),
            prefill_full=prefill_full,
            prefill_kv=prefill_kv,
            decode_tokens=decode_tok,
            action_tokens=action_tok,
            replay_tokens=replay_tok,
        ))
    return games


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", type=Path, default=Path("outputs/dec20/reference3553"))
    p.add_argument("--out", type=Path, default=Path("outputs/dec23/realsim"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("loading real 7B audited traces from", args.ref, flush=True)
    all_games = load_real_traces(args.ref, 3553)
    g500 = all_games[:500]
    g1000 = all_games[:1000]
    # Also compute average 15-step-like calibration check directly from real games
    step15 = [g for g in all_games if 12 <= g["num_steps"] <= 18]
    print(f"loaded {len(all_games)} train games; wins={sum(g['success'] for g in all_games)}; "
          f"12-18 step games={len(step15)}; "
          f"mean_prefill_full={sum(g['prefill_full'] for g in all_games)/len(all_games):.0f}; "
          f"mean_prefill_kv={sum(g['prefill_kv'] for g in all_games)/len(all_games):.0f}",
          flush=True)

    # Full matrix covering every scenario in docs/2026-12-18.md (default no_ttt per user note,
    # plus an explicit with_ttt sensitivity pair so exact TTT impact is also quantified).
    scenarios = [
        ("standard_K5_no_ttt", g500, SimConfig(seed=0, k_agents=5, include_ttt=False)),
        ("standard_K5_with_ttt", g500, SimConfig(seed=0, k_agents=5, include_ttt=True)),
        ("standard_K5_nokv", g500, SimConfig(seed=0, k_agents=5, kv_cache=False)),
        ("standard_K5_equal_split", g500, SimConfig(seed=0, k_agents=5, allocation="equal")),
        ("standard_K5_sync", g500, SimConfig(seed=0, k_agents=5, mode="sync")),
        ("standard_K10_no_ttt", g500, SimConfig(seed=0, k_agents=10)),
        ("standard_K10_sync", g500, SimConfig(seed=0, k_agents=10, mode="sync")),
        ("standard_K20_no_ttt", g500, SimConfig(seed=0, k_agents=20)),
        ("standard_K20_sync", g500, SimConfig(seed=0, k_agents=20, mode="sync")),
        ("disconnect_K10_1000", g1000, SimConfig(seed=0, k_agents=10, disconnect_frac=0.2)),
        ("disconnect_K20_1000", g1000, SimConfig(seed=0, k_agents=20, disconnect_frac=0.2)),
        ("disconnect_K5_1000", g1000, SimConfig(seed=0, k_agents=5, disconnect_frac=0.2)),
        ("worstcase_pick2_K10", g500, SimConfig(seed=0, k_agents=10, allocation="worstcase_pick2")),
        ("burst_clean_K10", g500, SimConfig(seed=0, k_agents=10, burst_class="Clean")),
        (
            "long_multiphase_K10_1000",
            g1000,
            SimConfig(seed=0, k_agents=10, allocation="multiphase"),
        ),
        ("full_3553_K5_no_ttt", all_games, SimConfig(seed=0, k_agents=5)),
        ("full_3553_K5_disconnect", all_games, SimConfig(seed=0, k_agents=5, disconnect_frac=0.2)),
    ]

    all_summaries = {}
    for name, games, cfg in scenarios:
        res = simulate_realistic(games, cfg, DEFAULT_TIERS)
        s = res["summary"]
        all_summaries[name] = s
        # Persist full event traces for key report figures.
        if name in (
            "standard_K5_no_ttt",
            "standard_K5_equal_split",
            "standard_K5_with_ttt",
            "disconnect_K10_1000",
            "disconnect_K20_1000",
            "worstcase_pick2_K10",
            "burst_clean_K10",
            "full_3553_K5_disconnect",
        ):
            (args.out / f"{name}.json").write_text(json.dumps(res, separators=(",", ":")))
        print(
            f"{name:26s} K={s['k_agents']:2d} n={s['n_games']:4d} "
            f"wall={s['total_wall_min']:6.1f}m T1/TK={s['t1_over_tk']*100:5.1f}% "
            f"commits={s['n_commits']:4d} tau(med/p90/max)={s['tau_median']:4.1f}/"
            f"{s['tau_p90']:4.1f}/{s['tau_max']:3d} ge50={s['tau_ge_50']:3d} "
            f"offbuf={s['offline_buffered_commits']:3d}",
            flush=True,
        )

    # Also compute exact 15-step typical durations matching docs/2026-12-18.md Table 2
    tier_15 = {}
    for tname, tier in DEFAULT_TIERS.items():
        avg_kv = sum(g["prefill_kv"] for g in step15) / len(step15)
        avg_full = sum(g["prefill_full"] for g in step15) / len(step15)
        avg_dec = sum(g["decode_tokens"] for g in step15) / len(step15)
        avg_env = 15 * 0.35
        dl_s = (7_730_000 * 8) / (tier.bw_mbps * 1e6)
        up_s = (1_441_792 * 8) / (tier.bw_mbps * 1e6)
        kv_s = avg_kv / tier.eff_prefill_tps + avg_dec / tier.eff_decode_tps + avg_env + dl_s
        full_s = avg_full / tier.eff_prefill_tps + avg_dec / tier.eff_decode_tps + avg_env + dl_s
        tier_15[tname] = dict(
            avg_steps=15, avg_prefill_kv=round(avg_kv, 1), avg_prefill_full=round(avg_full, 1),
            avg_decode=round(avg_dec, 1), kv_total_s=round(kv_s, 2),
            full_total_s=round(full_s, 2), dl_s=round(dl_s, 2), up_s=round(up_s, 2),
            ttt_anchor_s=tier.ttt_anchor_ms / 1000.0,
        )

    report = dict(
        source=(
            "outputs/dec20/reference3553 "
            "(real frozen Qwen2.5-7B-Instruct ALFWorld train traces)"
        ),
        caveat=(
            "Discrete-event timing replay using audited real 7B token counts and outcomes; "
            "no new GPU rollouts or online weight updates executed in this replay."
        ),
        speedups={
            f"K{k}": round(
                all_summaries[f"standard_K{k}_sync"]["total_wall_ms"]
                / all_summaries[f"standard_K{k}_no_ttt"]["total_wall_ms"],
                2,
            )
            for k in (5, 10, 20)
        },
        typical_15_step=tier_15,
        summaries=all_summaries,
    )
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("SPEEDUPS vs Sync:", report["speedups"])
    print("TYPICAL 15-STEP:", json.dumps(tier_15, ensure_ascii=False))
    print("SAVED:", args.out / "report.json")


if __name__ == "__main__":
    main()
