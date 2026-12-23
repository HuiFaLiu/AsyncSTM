"""Live GPU runner for full realistic async FL-Agent experiments (pure STM, NO LTM/LoRA/Q_L).

Supports:
- Methods: frozen, local, add, stale, asyncstm, matched (pure STM Module 1 gate + Module 2/3)
- Realistic K=10 (40:40:20, 1:2.6:9.3), Dirichlet Non-IID, 100/20/5 Mbps + jitter, 20% offline
  windows (3.5-7 min), per-step env latency, runtime jitter, idle gaps, LCP KV-Cache billing,
  and real GPU-measured 2-step AGN-TTT + rank-16 SVD packing.
- Strictly reads train split only; valid_unseen is never touched.
"""
import argparse
import importlib.metadata
import os
import sys
import time
from pathlib import Path

import torch
from probe import checksum, elapsed

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm as stm
from async_stm.sim import full_stm, live_realistic, schedule, server, store
from async_stm.sim.realistic import DEFAULT_TIERS, SimConfig


class LiveJournal:
    """Atomic per-job seal/replay compatible with weights_only=True."""

    def __init__(self, folder, compute):
        self.folder = Path(folder)
        self.compute = compute
        self.replayed = 0

    def __call__(self, job, state, q_g):
        stem = self.folder / f"A{job.agent}-{job.seq}"
        marker, payload = stem.with_suffix(".json"), stem.with_suffix(".pt")
        if marker.exists():
            entry = store.read(marker)
            if entry["job"] != vars(job):
                raise ValueError(f"replay diverged: {marker}")
            packet = None
            if entry["payload"]:
                if schedule.digest(payload) != entry["payload"]:
                    raise ValueError(f"corrupt packet: {payload}")
                packet = torch.load(payload, map_location="cpu", weights_only=True)
            self.replayed += 1
            return entry["metrics"], packet, entry["dynamic_ms"]
        metrics, packet, duration, trace = self.compute(job, state, q_g)
        if packet is not None:
            store.save_tensors(payload, packet)
        store.dump(
            marker,
            dict(
                job=vars(job),
                metrics=metrics,
                dynamic_ms=duration,
                payload=schedule.digest(payload) if packet is not None else None,
                trace=trace,
            ),
        )
        gate_info = (metrics.get("train") or {}).get("gate") or {}
        print(
            f"{stem} {job.task} base={job.base} off={int(job.was_offline)} "
            f"won={metrics['success']} pkt={packet is not None} "
            f"v_k={gate_info.get('v_k', -1):.2f} D_ms={duration}",
            flush=True,
        )
        return metrics, packet, duration


def load_train_subset(ref_dir, n_games):
    """Load real reference3553 train metadata (strictly train split only)."""
    ref_dir = Path(ref_dir)
    games = []
    for i in range(n_games):
        r = store.read(ref_dir / f"{i:04}.json")
        if r["split"] != "train":
            raise ValueError(f"forbidden split {r['split']} at {i}")
        steps = r["steps"]
        p_full, p_kv, d_tok = live_realistic.trace_tokens(r)
        replay = sum(len(s["prefix"]) + len(s["action_ids"]) - 1 for s in steps if s["action_ids"])
        # Real measured GPU0 F-add rate: 0.14684 ms/replay_token (median 1.62 s/win).
        ttt_est_ms = (2.0 * replay * 0.14684) if r["success"] else 0.0
        games.append(dict(
            idx=i,
            game=r["game"],
            task=r["task"],
            split=r["split"],
            sha256=r["sha256"],
            success_ref=bool(r["success"]),
            num_steps=len(steps),
            prefill_full=p_full,
            prefill_kv=p_kv,
            decode_tokens=d_tok,
            ttt_est_ms=ttt_est_ms,
        ))
    return games


def train_live_packet(
    model, heads, record, seed, method, q_g, supervision="full_vocab", tok=None,
    tau_gate=0.0, eta_norm=0.015,
):
    """Run real 2-step pure-STM AGN-TTT + norm cap + optional V_k gate + SVD pack."""
    if method == "frozen" or not stm.chunks(record, supervision=supervision, tok=tok):
        why = "frozen" if method == "frozen" else ("empty_mask" if record["success"] else "failed")
        return None, dict(reason=why, train_ms=0.0, pack_ms=0.0, supervision=supervision)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    delta, stats = stm.update(
        model, heads, record, lr=0.0015, epochs=2, supervision=supervision, tok=tok
    )
    stats["train_ms"] = elapsed(t0)
    stats["pack_ms"] = 0.0
    if delta is None:
        return None, stats

    delta, capped_norm, was_capped = full_stm.apply_update_norm_cap(delta, max_norm=0.05)
    stats["norm_after_cap"] = capped_norm
    stats["capped"] = bool(was_capped)

    if method in ("asyncstm", "matched"):
        gate = full_stm.overlap_and_value(
            delta, q_g=q_g, eta_norm=eta_norm, s_qual=1.0, tau_gate=tau_gate
        )
        gate["would_filter_040"] = bool(gate["v_k"] < 0.40)
        stats["gate"] = gate
        if not gate["passed"]:
            stats["reason"] = gate["reason"]
            return None, stats

    t1 = time.perf_counter()
    packet, s_sub = full_stm.pack_with_basis(
        delta, seed=online.seed_for(seed, record["game"], "svd"), rank=16, r_sub=8, niter=3
    )
    stats["pack_ms"] = elapsed(t1)
    stats["s_sub"] = s_sub
    stats.update(stm.compression_stats(delta, packet))
    if stats["decoded_norm"] == 0:
        stats["reason"] = "quantized_zero"
        return None, stats
    return packet, stats


def build_manifest(args, method, cfg, part_meta, initial):
    model_path = Path(os.environ["QWEN_DIR"])
    files = [
        Path(m.__file__)
        for m in (online, constrained, stm, full_stm, live_realistic, schedule, server, store)
    ] + [Path(__file__), Path("scripts/probe.py"), online.CONFIG, *model_path.glob("*.json")]
    return dict(
        method=method,
        n_games=args.n_games,
        k_agents=cfg.k_agents,
        seed=cfg.seed,
        alpha=cfg.alpha,
        tier_ratios=list(cfg.tier_ratios),
        disconnect_frac=cfg.disconnect_frac,
        disconnect_window_s=list(cfg.disconnect_window_s),
        kv_cache=cfg.kv_cache,
        include_ttt=cfg.include_ttt,
        tau_gate=args.tau_gate,
        eta_norm=args.eta_norm,
        supervision=args.supervision,
        base_hash=initial,
        budget_ms=part_meta["budget_ms"],
        mean_tv=part_meta["mean_tv"],
        row_totals=part_meta["row_totals"],
        tier_names=part_meta["tier_names"],
        gpu=torch.cuda.get_device_name(),
        python=sys.version,
        versions={
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "textworld", "numpy", "accelerate", "scipy")
        },
        files={str(p.resolve()): schedule.digest(p) for p in files},
        pure_stm_only=True,
        ltm_disabled=True,
        unseen_touched=False,
    )


def run_method(folder, model, tok, heads, args, method, games_all, cfg, base_params, initial):
    folder = Path(folder)
    tier_list, queues, part_meta = live_realistic.partition_live_games(
        games_all, cfg, DEFAULT_TIERS
    )
    by_game = {g["game"]: g for g in games_all}
    manifest = build_manifest(args, method, cfg, part_meta, initial)
    store.verify(folder / "run_manifest.json", manifest)
    if (folder / "complete.json").exists():
        print("already complete", folder, flush=True)
        return

    stm.pull(heads)
    zero = {k: head.pulled.detach().cpu().clone() for k, head in heads.items()}
    srv = full_stm.FullSTMServer(method, zero, compute_device=model.device)

    def compute(job, state_cpu, q_g_cpu):
        if server.fingerprint(state_cpu) != job.state_hash:
            raise RuntimeError("mutated start weights")
        state_gpu = {k: w.to(model.device, torch.float32) for k, w in state_cpu.items()}
        stm.pull(heads, state_gpu)
        torch.manual_seed(online.seed_for(cfg.seed, job.game, "rollout"))
        torch.cuda.reset_peak_memory_stats()
        g_meta = by_game[job.game]
        env_row = {k: g_meta[k] for k in ("split", "game", "task", "sha256")}
        with torch.inference_mode():
            record = constrained.episode(model, tok, env_row, cfg.seed)
        steps = record["steps"]
        if any(tok.decode(s["action_ids"]) != s["raw"] for s in steps if s["action_ids"]):
            raise ValueError("action round trip failure")
        packet, stats = train_live_packet(
            model, heads, record, cfg.seed, method, q_g_cpu,
            supervision=args.supervision, tok=tok,
            tau_gate=args.tau_gate, eta_norm=args.eta_norm,
        )
        if any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise RuntimeError("residual leaked")
        dur_ms, cost_detail = live_realistic.live_cost_ms(
            record, stats["train_ms"], stats["pack_ms"],
            tier_list[job.agent - 1], cfg, cfg.seed, job.game,
        )
        metrics = {
            k: record[k]
            for k in ("success", "reason", "wall_s", "prefill_tokens", "decode_tokens")
        }
        metrics.update(
            method=method,
            seed=cfg.seed,
            train=stats,
            cost=cost_detail,
            dynamic_cost_ms=dur_ms,
            actions=len(steps),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        return metrics, packet, dur_ms, record

    def save_cut(cut, state_cpu):
        key = cut["state_hash"]
        path = folder / "snapshots" / (key + ".pt")
        if path.exists():
            store.load_state(path.parent, key, "cpu")
        else:
            if server.fingerprint(state_cpu) != key:
                raise ValueError("snapshot mismatch")
            store.save_tensors(path, state_cpu)
        store.verify(folder / "cuts" / f"{cut['agent']}-{cut['percent']}.json", cut)

    journal = LiveJournal(folder / "sealed", compute)
    t_wall = time.perf_counter()
    episodes, commits, cuts, transfers, sim_meta = live_realistic.simulate_live_realistic(
        tier_list, queues, cfg, part_meta["budget_ms"], srv, journal, save_cut
    )
    stm.pull(heads)
    after = checksum(base_params)
    if after != initial:
        raise RuntimeError("base model changed")

    store.lines(folder / "episodes.jsonl", episodes)
    store.lines(folder / "commits.jsonl", commits)
    store.lines(folder / "transfers.jsonl", transfers)
    schedule.dump_csv(folder / "cuts.csv", cuts)
    store.dump(folder / "sim_meta.json", dict(**sim_meta, partition=part_meta))

    taus = [c["tau_commit"] for c in commits]
    summary = dict(
        method=method,
        tasks=len(episodes),
        successes=sum(e["success"] for e in episodes),
        packets=sum(e["valid"] for e in episodes),
        gate_filtered=sum(
            1 for e in episodes
            if e["success"] and ((e.get("train") or {}).get("gate") or {}).get("passed") is False
        ),
        commits=len(commits),
        replayed=journal.replayed,
        budget_ms=sim_meta["budget_ms"],
        end_ms=sim_meta["end_ms"],
        tau_max=max(taus) if taus else 0,
        tau_ge_30=sum(t >= 30 for t in taus),
        tau_ge_50=sum(t >= 50 for t in taus),
        offline_buffered=sum(1 for c in commits if c.get("was_offline_buffered")),
        drift_removed=sum(1 for c in commits if c.get("drift_removed")),
        gpu_elapsed_s=round(time.perf_counter() - t_wall, 2),
        base_after=after,
        hashes={
            k: schedule.digest(folder / k)
            for k in ("episodes.jsonl", "commits.jsonl", "cuts.csv", "run_manifest.json")
        },
    )
    store.dump(folder / "complete.json", summary)
    print("COMPLETE", folder, summary, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", type=Path, default=Path("outputs/dec20/reference3553"))
    p.add_argument("--root", type=Path, default=Path("outputs/dec23/live_k10_500"))
    p.add_argument("--n-games", type=int, default=500)
    p.add_argument("--k-agents", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--disconnect-frac", type=float, default=0.2)
    p.add_argument("--dwin-min-s", type=float, default=210.0)
    p.add_argument("--dwin-max-s", type=float, default=420.0)
    p.add_argument("--no-kv-cache", action="store_true")
    p.add_argument("--no-ttt-time", action="store_true")
    p.add_argument("--tau-gate", type=float, default=0.0)
    p.add_argument("--eta-norm", type=float, default=0.015)
    p.add_argument("--supervision", choices=stm.SUPERVISION_MODES, default="full_vocab")
    p.add_argument("methods", nargs="+", choices=full_stm.SUPPORTED_METHODS)
    args = p.parse_args()

    cfg = SimConfig(
        seed=args.seed,
        k_agents=args.k_agents,
        alpha=args.alpha,
        disconnect_frac=args.disconnect_frac,
        disconnect_window_s=(args.dwin_min_s, args.dwin_max_s),
        kv_cache=not args.no_kv_cache,
        include_ttt=not args.no_ttt_time,
    )
    games_all = load_train_subset(args.ref, args.n_games)
    args.root.mkdir(parents=True, exist_ok=True)
    model, tok = online.load_model()
    base_params = list(model.parameters())
    initial = checksum(base_params)
    heads = stm.install(model)
    online.generate(model, tok.encode("Hello"), {tok.eos_token_id})
    for method in args.methods:
        run_method(
            args.root / method, model, tok, heads, args, method,
            games_all, cfg, base_params, initial,
        )


if __name__ == "__main__":
    main()
