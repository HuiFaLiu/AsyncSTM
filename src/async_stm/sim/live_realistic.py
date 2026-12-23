"""Live GPU discrete-event engine using full realistic async deployment parameters.

Reuses Tier 1/2/3 specs (40:40:20, 1:2.6:9.3), 100/20/5 Mbps uplink (1.44 MB) & downlink (7.73 MB)
with jitter, intermittent offline windows (local outbox buffering + reconnect burst -> high tau),
per-step env latency, runtime jitter, idle gaps, and real LCP KV-Cache billing toggle.

Strict causal guarantees:
- Launch downloads pin the server's version at dl_start_ms (never peek at future commits).
- Offline agents NEVER pull from the cloud and buffer finished packets until reconnect.
- Uplink packets serialize per-agent on a non-blocking channel overlapping the next episode.
- Deterministic per-game/per-step seeds ensure fair comparison & bit-exact Journal replay.
"""
import hashlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from .realistic import (
    DEFAULT_TIERS,
    DOWNLINK_BYTES,
    UPLINK_BYTES,
    assign_tiers,
    transfer_ms,
)
from .schedule import quotas


def det_rng(seed, *parts):
    """Cross-process deterministic RNG independent of PYTHONHASHSEED."""
    raw = "|".join([str(seed), *[str(p) for p in parts]]).encode()
    digest = hashlib.sha256(raw).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def trace_tokens(record):
    """Compute real prefill_full, true LCP prefill_kv, and decode_tokens from a live episode."""
    steps = record["steps"]
    p_full = 0
    p_kv = 0
    prev_full = []
    for s in steps:
        pref = s["prefix"]
        p_full += len(pref)
        shared = lcp_len(prev_full, pref) if prev_full else 0
        p_kv += max(1, len(pref) - shared)
        prev_full = pref + s["generated"]
    d_tok = sum(s["decode_tokens"] for s in steps)
    return p_full, p_kv, d_tok


def live_cost_ms(record, train_ms, pack_ms, tier, cfg, seed, game):
    """Compute real-GPU-grounded episode virtual duration for a given Tier & SimConfig."""
    p_full, p_kv, d_tok = trace_tokens(record)
    p_tok = p_kv if cfg.kv_cache else p_full
    rng = det_rng(seed, game, "cost")
    jit = float(np.clip(rng.lognormal(0.0, 0.15), cfg.compute_jitter[0], cfg.compute_jitter[1]))
    infer_ms = (p_tok / tier.eff_prefill_tps + d_tok / tier.eff_decode_tps) * 1000.0 * jit
    n_steps = len(record["steps"])
    env_ms = float(rng.uniform(cfg.env_step_s[0], cfg.env_step_s[1], size=n_steps).sum() * 1000.0)
    # Anchor Tier 1 TTT directly to actual GPU-measured (train_ms + pack_ms); scale others by ratio.
    ttt_scale = (tier.ttt_anchor_ms / 1500.0) if tier.ttt_anchor_ms > 0 else 1.0
    ttt_ms = (train_ms + pack_ms) * ttt_scale * jit if cfg.include_ttt else 0.0
    total_ms = max(1, int(round(infer_ms + env_ms + ttt_ms)))
    return total_ms, dict(
        prefill_full=p_full,
        prefill_kv=p_kv,
        decode_tokens=d_tok,
        num_steps=n_steps,
        infer_ms=round(infer_ms, 2),
        env_ms=round(env_ms, 2),
        ttt_ms=round(ttt_ms, 2),
        jitter=round(jit, 4),
    )


def nominal_budget_ms(ref_games, tier_list, queues, cfg):
    """Compute a single shared virtual budget from reference stats for common 0..100% cuts."""
    by_game = {g["game"]: g for g in ref_games}
    ends = []
    for a, tier in enumerate(tier_list, start=1):
        t = 0
        for g in queues[a]:
            rec = by_game[g["game"]]
            p_tok = rec["prefill_kv"] if cfg.kv_cache else rec["prefill_full"]
            inf = (p_tok / tier.eff_prefill_tps + rec["decode_tokens"] / tier.eff_decode_tps) * 1000
            env = rec["num_steps"] * 0.5 * sum(cfg.env_step_s) * 1000
            idle = 0.5 * sum(cfg.idle_s) * 1000 if t > 0 else 0
            dl = (cfg.downlink_bytes * 8.0) / (tier.bw_mbps * 1000.0) + 50.0
            ttt = (rec["ttt_est_ms"] * (tier.ttt_anchor_ms / 1500.0)) if cfg.include_ttt else 0.0
            t += int(round(inf + env + idle + dl + ttt))
        ends.append(t)
    return max(ends)


def partition_live_games(games, cfg, tiers=DEFAULT_TIERS):
    """Deterministic Dirichlet(alpha) Non-IID, throughput-balanced queues (same across runs)."""
    tier_list = assign_tiers(cfg.k_agents, cfg.tier_ratios, tiers)
    rng = det_rng(cfg.seed, "partition", cfg.k_agents, cfg.alpha, len(games))
    labels = np.array([g["task"] for g in games])
    classes_arr, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    classes = [str(c) for c in classes_arr]
    k = cfg.k_agents

    # Nominal per-game cost matrix [k, n_games] -> class means [k, n_classes] for quotas()
    costs = np.zeros((k, len(games)), dtype=np.float64)
    for ai, tier in enumerate(tier_list):
        dl_s = (cfg.downlink_bytes * 8.0) / (tier.bw_mbps * 1e6) + 0.05
        ttt_scale = (tier.ttt_anchor_ms / 1500.0) if cfg.include_ttt else 0.0
        for gi, g in enumerate(games):
            p_tok = g["prefill_kv"] if cfg.kv_cache else g["prefill_full"]
            inf_s = p_tok / tier.eff_prefill_tps + g["decode_tokens"] / tier.eff_decode_tps
            env_s = g["num_steps"] * 0.5 * sum(cfg.env_step_s)
            idle_s = 0.5 * sum(cfg.idle_s)
            ttt_s = (g.get("ttt_est_ms", 0.0) / 1000.0) * ttt_scale
            costs[ai, gi] = max(1.0, (inf_s + env_s + idle_s + dl_s + ttt_s) * 1000.0)
    means = np.array([costs[:, inv == j].mean(axis=1) for j in range(len(classes))]).T
    pref = rng.dirichlet(np.full(k, cfg.alpha), size=len(classes)).T
    q_mat = quotas(pref, counts, means)

    by_task = defaultdict(list)
    for g in games:
        by_task[g["task"]].append(g)
    class_counts = {c: len(by_task[c]) for c in classes}
    for c in classes:
        idx = rng.permutation(len(by_task[c]))
        by_task[c] = [by_task[c][i] for i in idx]

    queues = {a: [] for a in range(1, cfg.k_agents + 1)}
    for j, c in enumerate(classes):
        off = 0
        for a in range(1, cfg.k_agents + 1):
            n = int(q_mat[a - 1, j])
            queues[a].extend(by_task[c][off:off + n])
            off += n
    for a in queues:
        arr = queues[a]
        perm = rng.permutation(len(arr))
        queues[a] = [arr[i] for i in perm]

    row_totals = [len(queues[a]) for a in range(1, cfg.k_agents + 1)]
    # Mean total variation distance across clients' class distributions
    glob = np.array([class_counts[c] for c in classes], dtype=float)
    glob /= glob.sum()
    tvs = []
    for a in range(1, cfg.k_agents + 1):
        cnt = np.array([sum(1 for g in queues[a] if g["task"] == c) for c in classes], dtype=float)
        if cnt.sum() > 0:
            tvs.append(0.5 * float(np.abs(cnt / cnt.sum() - glob).sum()))
    budget_ms = nominal_budget_ms(games, tier_list, queues, cfg)
    meta = dict(
        classes=classes,
        tier_names=[t.name for t in tier_list],
        row_totals=row_totals,
        quotas=q_mat.tolist(),
        mean_tv=round(sum(tvs) / max(1, len(tvs)), 4),
        budget_ms=budget_ms,
    )
    return tier_list, queues, meta


def build_offline_windows(cfg, budget_ms):
    """Deterministic per-agent offline windows (3.5-7 min, 20% agents by default)."""
    if cfg.disconnect_frac <= 0.0:
        return {}
    rng = det_rng(cfg.seed, "offline", cfg.k_agents, cfg.disconnect_frac)
    n_off = max(1, int(round(cfg.k_agents * cfg.disconnect_frac)))
    chosen = sorted(int(x) + 1 for x in rng.choice(cfg.k_agents, size=n_off, replace=False))
    windows = {}
    for a in chosen:
        cur = int(rng.uniform(180_000, min(360_000, max(185_000, budget_ms * 0.25))))
        wins = []
        while cur < int(budget_ms * 0.90):
            dur = int(rng.uniform(cfg.disconnect_window_s[0], cfg.disconnect_window_s[1]) * 1000.0)
            end = min(int(budget_ms * 0.95), cur + dur)
            if end > cur:
                wins.append((cur, end))
            gap = int(
                rng.uniform(cfg.disconnect_repeat_gap_s[0], cfg.disconnect_repeat_gap_s[1]) * 1000.0
            )
            cur = end + gap
        if wins:
            windows[a] = wins
    return windows


def _is_offline(windows, t_ms):
    return any(s <= t_ms < e for s, e in windows)


@dataclass(frozen=True)
class LiveStart:
    agent: int
    seq: int
    game: str
    task: str
    launch_ms: int
    start_ms: int
    download_ms: int
    base: int
    state_hash: str
    was_offline: bool


def simulate_live_realistic(tier_list, queues, cfg, budget_ms, server, worker, snapshot):
    """Deterministic live-GPU async simulation with network, offline windows, and common cuts.

    worker(job, immutable_state, immutable_q_g) -> (metrics, packet_or_None, dynamic_ms)
    """
    method = server.method
    local = method == "local"
    frozen = method == "frozen"
    offline_wins = {} if (local or frozen) else build_offline_windows(cfg, budget_ms)

    rem = {a: deque(q) for a, q in queues.items()}
    seq = Counter()
    cached_v = Counter()
    cached_h = {}
    cached_state = {}
    cached_qg = {}
    for a in rem:
        v, h, st = server.read(a)
        cached_v[a] = v
        cached_h[a] = h
        cached_state[a] = st
        cached_qg[a] = server.read_q_g(a)

    outbox = defaultdict(deque)
    uplink_free = Counter()
    last_commit = Counter()
    deadlines = deque((i * budget_ms // 5, i * 20) for i in range(6))

    episodes, commits, cuts, transfers = [], [], [], []
    # Heap entries: (time_ms, prio, tie, kind, payload)
    # prio: 0=commit, 1=ep_done, 2=reconnect, 3=dl_done, 4=launch_req
    heap = []
    tie_seq = 0

    def push(t_ms, prio, kind, payload):
        nonlocal tie_seq
        tie_seq += 1
        heappush(heap, (t_ms, prio, tie_seq, kind, payload))

    def save_cut(ms, pct):
        slots = list(rem) if local else [0]
        for slot in slots:
            v, h, st = server.read(slot)
            done_eps = [e for e in episodes if not slot or e["agent"] == slot]
            cut = dict(
                percent=pct,
                cut_ms=ms,
                agent=slot,
                version=v,
                state_hash=h,
                commit_ms=last_commit[slot],
                completed=len(done_eps),
                successes=sum(e["success"] for e in done_eps),
                packets=sum(e["valid"] for e in done_eps),
                buffered=sum(len(outbox[k]) for k in (([slot] if slot else list(rem)))),
            )
            snapshot(cut, st)
            cuts.append(cut)

    def net_latency(n_bytes, tier, tag):
        r = det_rng(cfg.seed, "net", tag)
        jit = float(np.clip(r.lognormal(0.0, 0.12), cfg.bw_jitter[0], cfg.bw_jitter[1]))
        rtt = float(r.uniform(*tier.rtt_ms_range))
        return transfer_ms(n_bytes, tier.bw_mbps, rtt, jit)

    def drain_outbox(a, now):
        if _is_offline(offline_wins.get(a, ()), now):
            return
        tier = tier_list[a - 1]
        while outbox[a]:
            ev, packet, was_buf = outbox[a].popleft()
            tx_start = max(now, uplink_free[a])
            tx_ms = net_latency(cfg.uplink_bytes, tier, f"up|{ev['packet_id']}")
            tx_end = tx_start + tx_ms
            # If link drops mid-flight, buffer until reconnect end.
            drop_end = next(
                (we for ws, we in offline_wins.get(a, ()) if tx_start < we and ws <= tx_end),
                None,
            )
            if drop_end is not None:
                outbox[a].appendleft((ev, packet, True))
                break
            uplink_free[a] = tx_end
            ev["was_offline_buffered"] = bool(was_buf)
            ev["tx_start_ms"] = tx_start
            ev["tx_ms"] = tx_ms
            transfers.append(dict(
                direction="up", agent=a, packet_id=ev["packet_id"],
                start_ms=tx_start, end_ms=tx_end, bytes=cfg.uplink_bytes, buffered=bool(was_buf),
            ))
            push(tx_end, 0, "commit", (a, ev, packet))

    while deadlines and deadlines[0][0] == 0:
        save_cut(*deadlines.popleft())

    for a, wins in offline_wins.items():
        for _, we in wins:
            push(we, 2, "reconnect", a)
    for a in rem:
        if rem[a]:
            push(0, 4, "launch_req", a)

    now = 0
    while heap:
        t = heap[0][0]
        while deadlines and deadlines[0][0] < t:
            save_cut(*deadlines.popleft())
        now = t
        # Drain all events at exact timestamp `now` respecting priority order.
        while heap and heap[0][0] == now:
            _, _, _, kind, payload = heappop(heap)
            if kind == "commit":
                a, ev, packet = payload
                slot = a if local else 0
                pre = server.read(slot)[0]
                detail = server.commit(a, ev, packet, now)
                after, h, _ = server.read(slot)
                if after != pre + 1:
                    raise ValueError("non-unit commit")
                last_commit[slot] = now
                ev.update(
                    accepted=True,
                    commit_ms=now,
                    tau_commit=pre - ev["base"],
                    version_after=after,
                )
                commits.append(dict(
                    agent=a,
                    slot=slot,
                    commit_ms=now,
                    before=pre,
                    after=after,
                    packet_id=ev["packet_id"],
                    game=ev["game"],
                    task=ev["task"],
                    tier=tier_list[a - 1].name,
                    base=ev["base"],
                    finish_ms=ev["finish_ms"],
                    tau_commit=pre - ev["base"],
                    was_offline_buffered=ev.get("was_offline_buffered", False),
                    state_hash=h,
                    **detail,
                ))
            elif kind == "ep_done":
                job, info, packet, dur_ms = payload
                a = job.agent
                slot = a if local else 0
                srv_v = server.read(slot)[0]
                ev = dict(
                    **vars(job),
                    **info,
                    tier=tier_list[a - 1].name,
                    finish_ms=now,
                    duration_ms=dur_ms,
                    arrival_version=srv_v,
                    valid=packet is not None,
                    accepted=False,
                    tau_arr=(srv_v - job.base) if packet is not None else None,
                    packet_id=f"A{a}-{job.seq}" if packet is not None else None,
                )
                episodes.append(ev)
                if packet is not None:
                    if local:
                        # Local-only: no network, commit immediately to own isolated slot.
                        pre = server.read(a)[0]
                        detail = server.commit(a, ev, packet, now)
                        after, h, st = server.read(a)
                        last_commit[a] = now
                        cached_v[a], cached_h[a], cached_state[a] = after, h, st
                        cached_qg[a] = server.read_q_g(a)
                        ev.update(
                            accepted=True, commit_ms=now, tau_commit=pre - ev["base"],
                            version_after=after, was_offline_buffered=False, tx_ms=0,
                        )
                        commits.append(dict(
                            agent=a, slot=a, commit_ms=now, before=pre, after=after,
                            packet_id=ev["packet_id"], game=ev["game"], task=ev["task"],
                            tier=tier_list[a - 1].name, base=ev["base"], finish_ms=now,
                            tau_commit=pre - ev["base"], was_offline_buffered=False,
                            state_hash=h, **detail,
                        ))
                    else:
                        off = _is_offline(offline_wins.get(a, ()), now)
                        outbox[a].append((ev, packet, off))
                        drain_outbox(a, now)
                if rem[a]:
                    r = det_rng(cfg.seed, job.game, "idle")
                    idle_ms = int(round(r.uniform(cfg.idle_s[0], cfg.idle_s[1]) * 1000.0))
                    push(now + idle_ms, 4, "launch_req", a)
            elif kind == "reconnect":
                a = payload
                drain_outbox(a, now)
            elif kind == "dl_done":
                a, g, launch_ms, dl_ms, pv, ph, pstate, pqg = payload
                cached_v[a], cached_h[a], cached_state[a], cached_qg[a] = pv, ph, pstate, pqg
                seq[a] += 1
                job = LiveStart(
                    agent=a, seq=seq[a], game=g["game"], task=g["task"],
                    launch_ms=launch_ms, start_ms=now, download_ms=dl_ms,
                    base=pv, state_hash=ph, was_offline=False,
                )
                info, packet, dur_ms = worker(job, pstate, pqg)
                if type(dur_ms) is not int or dur_ms <= 0:
                    raise ValueError("invalid duration")
                if packet is not None and (not info["success"] or frozen):
                    raise ValueError("ineligible packet")
                push(now + dur_ms, 1, "ep_done", (job, info, packet, dur_ms))
            elif kind == "launch_req":
                a = payload
                if not rem[a]:
                    continue
                g = rem[a].popleft()
                off = _is_offline(offline_wins.get(a, ()), now)
                slot = a if local else 0
                srv_v, srv_h, srv_state = server.read(slot)
                srv_qg = server.read_q_g(slot)
                if not local and not frozen and not off and cached_v[a] < srv_v:
                    dl_ms = net_latency(
                        cfg.downlink_bytes, tier_list[a - 1], f"dl|{a}|{seq[a] + 1}"
                    )
                    transfers.append(dict(
                        direction="down", agent=a, game=g["game"],
                        start_ms=now, end_ms=now + dl_ms, bytes=cfg.downlink_bytes, version=srv_v,
                    ))
                    push(
                        now + dl_ms, 3, "dl_done",
                        (a, g, now, dl_ms, srv_v, srv_h, srv_state, srv_qg),
                    )
                else:
                    seq[a] += 1
                    job = LiveStart(
                        agent=a, seq=seq[a], game=g["game"], task=g["task"],
                        launch_ms=now, start_ms=now, download_ms=0,
                        base=cached_v[a], state_hash=cached_h[a], was_offline=off,
                    )
                    info, packet, dur_ms = worker(job, cached_state[a], cached_qg[a])
                    if type(dur_ms) is not int or dur_ms <= 0:
                        raise ValueError("invalid duration")
                    if packet is not None and (not info["success"] or frozen):
                        raise ValueError("ineligible packet")
                    push(now + dur_ms, 1, "ep_done", (job, info, packet, dur_ms))
        while deadlines and deadlines[0][0] == now:
            save_cut(*deadlines.popleft())

    while deadlines:
        save_cut(*deadlines.popleft())
    # Ensure no packets were orphaned in any outbox (e.g. if stream ends during an offline window).
    orphan_flush = max([now] + [we for ws in offline_wins.values() for _, we in ws])
    if any(outbox.values()):
        for a in list(outbox):
            if outbox[a]:
                drain_outbox(a, orphan_flush)
        # Drain remaining commit events.
        while heap:
            t, _, _, kind, payload = heappop(heap)
            if kind != "commit":
                continue
            now = max(now, t)
            a, ev, packet = payload
            slot = a if local else 0
            pre = server.read(slot)[0]
            detail = server.commit(a, ev, packet, now)
            after, h, _ = server.read(slot)
            last_commit[slot] = now
            ev.update(
                accepted=True, commit_ms=now, tau_commit=pre - ev["base"], version_after=after
            )
            commits.append(dict(
                agent=a, slot=slot, commit_ms=now, before=pre, after=after,
                packet_id=ev["packet_id"], game=ev["game"], task=ev["task"],
                tier=tier_list[a - 1].name, base=ev["base"], finish_ms=ev["finish_ms"],
                tau_commit=pre - ev["base"],
                was_offline_buffered=ev.get("was_offline_buffered", False),
                state_hash=h, **detail,
            ))
    if any(outbox.values()):
        raise RuntimeError("unflushed offline outbox")
    save_cut(now, "end")
    meta = dict(
        budget_ms=budget_ms,
        end_ms=now,
        offline_windows={str(a): w for a, w in offline_wins.items()},
        uplink_bytes=UPLINK_BYTES,
        downlink_bytes=DOWNLINK_BYTES,
    )
    return episodes, commits, cuts, transfers, meta
