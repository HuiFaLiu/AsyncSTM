"""Full realistic async FL-Agent discrete-event simulator (STM-only, no LTM/LoRA/Q_L).

Uses only the asynchronous deployment parameters from docs/2026-12-18.md (never the dropped LTM):

Models heterogeneous Tier 1/2/3 edge devices (40:40:20 default), per-step environment latency,
KV-Cache longest-common-prefix reuse billing (with toggle), controlled runtime jitter,
user idle gaps, non-blocking uplink (1.44 MB) & downlink incremental pull (7.73 MB) over
100/20/5 Mbps links with jitter, intermittent offline windows with local outbox buffering and
reconnection bursts (naturally producing staleness tau ~ 50-80), throughput-balanced Non-IID
quotas (or equal-count / worst-case Pick2-to-slow / burst / multi-phase scenarios), and
active-node Sync barrier baselines.

Pure discrete-event timing simulator — does not modify model weights or read valid_unseen.
"""
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from heapq import heappop, heappush

import numpy as np

from .schedule import quotas

UPLINK_BYTES = 1_441_792  # Qwen2.5-7B rank-16 fp16 low-rank packet (measured 1.44 MB)
DOWNLINK_BYTES = 7_730_000  # Incremental delta + Q_G (~7.73 MB, docs/03_experiment_protocol.md)


@dataclass(frozen=True)
class TierSpec:
    name: str
    prefill_tps: float
    decode_tps: float
    bw_mbps: float
    throttle: float = 1.0
    ttt_anchor_ms: float = 0.0
    ttt_ref_tokens: float = 1500.0
    rtt_ms_range: tuple = (20.0, 80.0)

    @property
    def eff_prefill_tps(self):
        return self.prefill_tps * self.throttle

    @property
    def eff_decode_tps(self):
        return self.decode_tps * self.throttle


DEFAULT_TIERS = {
    "tier1": TierSpec("tier1", 4000.0, 135.0, 100.0, throttle=1.0, ttt_anchor_ms=1500.0),
    "tier2": TierSpec("tier2", 1000.0, 35.0, 20.0, throttle=1.0, ttt_anchor_ms=5500.0),
    "tier3": TierSpec("tier3", 350.0, 12.0, 5.0, throttle=0.65, ttt_anchor_ms=15000.0),
}


@dataclass(frozen=True)
class SimConfig:
    seed: int = 0
    k_agents: int = 5
    tier_ratios: tuple = (0.4, 0.4, 0.2)
    alpha: float = 0.5
    allocation: str = "by_class"  # by_class | equal | worstcase_pick2 | multiphase
    kv_cache: bool = True
    include_ttt: bool = False
    env_step_s: tuple = (0.2, 0.5)
    compute_jitter: tuple = (0.8, 1.25)
    bw_jitter: tuple = (0.75, 1.25)
    idle_s: tuple = (0.5, 3.0)
    uplink_bytes: int = UPLINK_BYTES
    downlink_bytes: int = DOWNLINK_BYTES
    disconnect_frac: float = 0.0
    disconnect_window_s: tuple = (210.0, 420.0)  # 3.5-7.0 min
    disconnect_repeat_gap_s: tuple = (480.0, 900.0)
    mode: str = "async"  # async | sync
    burst_class: str = None  # optional class clustered into a burst window


@dataclass
class AgentState:
    agent_id: int
    tier: TierSpec
    queue: deque = field(default_factory=deque)
    cached_version: int = 0
    offline_windows: list = field(default_factory=list)
    outbox: deque = field(default_factory=deque)
    uplink_busy_until: int = 0
    inflight_job: dict = None
    last_finish_ms: int = 0


def assign_tiers(k_agents, ratios=(0.4, 0.4, 0.2), tiers=DEFAULT_TIERS):
    """Assign Tier 1/2/3 counts matching ratios exactly (sums to k_agents)."""
    names = ("tier1", "tier2", "tier3")
    raw = [k_agents * r for r in ratios]
    counts = [int(math.floor(x)) for x in raw]
    left = k_agents - sum(counts)
    order = sorted(range(3), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:left]:
        counts[i] += 1
    if sum(counts) != k_agents or any(c < 0 for c in counts):
        raise ValueError("invalid tier ratios")
    result = []
    for name, c in zip(names, counts):
        result.extend([tiers[name]] * c)
    return result


def transfer_ms(n_bytes, bw_mbps, rtt_ms, jitter_factor):
    """Transmission latency in integer ms (bits / Mbps -> ms)."""
    if n_bytes <= 0:
        return 0
    if bw_mbps <= 0 or jitter_factor <= 0:
        raise ValueError("bandwidth and jitter must be positive")
    eff_mbps = bw_mbps / jitter_factor
    tx_ms = (n_bytes * 8.0) / (eff_mbps * 1000.0)
    return max(1, int(round(tx_ms + rtt_ms)))


def nominal_episode_ms(game, tier, cfg):
    """Deterministic expected episode compute + env + optional TTT duration (no jitter)."""
    p_tok = game["prefill_kv"] if cfg.kv_cache else game["prefill_full"]
    d_tok = game["decode_tokens"]
    compute_ms = 1000.0 * (p_tok / tier.eff_prefill_tps + d_tok / tier.eff_decode_tps)
    env_mean = 0.5 * (cfg.env_step_s[0] + cfg.env_step_s[1]) * 1000.0
    env_ms = game["num_steps"] * env_mean
    ttt_ms = 0.0
    if cfg.include_ttt and game["success"] and game["action_tokens"] > 0:
        ttt_ms = tier.ttt_anchor_ms * (game["action_tokens"] / tier.ttt_ref_tokens)
        # Scale gently using actual replay cost ratio so short vs long episodes spread naturally.
        ttt_ms = max(200.0, ttt_ms * (1.0 + game["replay_tokens"] / 50000.0))
    return max(1, int(round(compute_ms + env_ms + ttt_ms)))


def build_offline_windows(agents, est_horizon_ms, cfg, rng):
    """Pick disconnect_frac of agents to experience 3.5-7 min offline intervals."""
    if cfg.disconnect_frac <= 0 or est_horizon_ms <= 0:
        return
    n_off = max(1, int(round(len(agents) * cfg.disconnect_frac)))
    # Prefer a mix spanning fast/mid/slow tiers (deterministic shuffle).
    chosen = rng.choice(len(agents), size=min(n_off, len(agents)), replace=False)
    for idx in sorted(chosen):
        windows = []
        # First outage begins early enough (10%-28% of horizon) so active work overlaps it.
        t = int(est_horizon_ms * rng.uniform(0.10, 0.28))
        if t <= 30_000 and est_horizon_ms > 120_000:
            t = 30_000
        while t < est_horizon_ms * 0.90:
            dur = int(rng.uniform(*cfg.disconnect_window_s) * 1000.0)
            end = min(int(est_horizon_ms * 0.96), t + dur)
            if end - t >= 60_000:
                windows.append((t, end))
            gap = int(rng.uniform(*cfg.disconnect_repeat_gap_s) * 1000.0)
            t = end + gap
        agents[idx].offline_windows = windows


def is_offline(agent, t_ms):
    for s, e in agent.offline_windows:
        if s <= t_ms < e:
            return e
    return None


def next_online_ms(agent, t_ms):
    cur = t_ms
    while True:
        end = is_offline(agent, cur)
        if end is None:
            return cur
        cur = end


def partition_games(games, agent_tiers, cfg):
    """Allocate each game exactly once across agents under the requested scenario."""
    k = len(agent_tiers)
    n = len(games)
    if n < k or k < 2:
        raise ValueError("need at least as many games as agents and >= 2 agents")
    def rng(i):
        return np.random.default_rng([cfg.seed, i])
    labels = np.array([g["task"] for g in games])
    classes, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    # Use mean nominal episode duration (including expected downlink when online).
    costs = np.array([
        [nominal_episode_ms(g, tier, cfg) for g in games]
        for tier in agent_tiers
    ], dtype=np.float64)
    means = np.array([costs[:, inv == j].mean(axis=1) for j in range(len(classes))]).T

    if cfg.allocation == "equal":
        q = np.zeros((k, len(classes)), dtype=int)
        for c, cnt in enumerate(counts):
            base, rem = divmod(int(cnt), k)
            q[:, c] = base
            q[:rem, c] += 1
    elif cfg.allocation == "worstcase_pick2":
        # Bind scarce hard Pick2 games preferentially to Tier 3 (slowest) agents,
        # balance remaining classes by throughput quotas.
        pref = rng(0).dirichlet([cfg.alpha] * k, size=len(classes)).T
        q = quotas(pref, counts, means)
        if "Pick2" in classes:
            p2_idx = list(classes).index("Pick2")
            total_p2 = int(counts[p2_idx])
            slow_ids = [i for i, t in enumerate(agent_tiers) if t.name == "tier3"]
            if not slow_ids:
                slow_ids = [k - 1]
            q[:, p2_idx] = 0
            # Give up to 80% of Pick2 to slow nodes (capped so slow nodes don't lose all variety).
            give_slow = min(total_p2, max(1, int(round(0.80 * total_p2))))
            for i, id_ in enumerate(slow_ids):
                share = give_slow // len(slow_ids) + (1 if i < give_slow % len(slow_ids) else 0)
                q[id_, p2_idx] = share
            rem = total_p2 - q[:, p2_idx].sum()
            mid_ids = [i for i, t in enumerate(agent_tiers) if t.name != "tier3"]
            for i in range(rem):
                q[mid_ids[i % len(mid_ids)], p2_idx] += 1
    else:
        # Standard Dirichlet(alpha=0.5) Non-IID balanced by nominal workload.
        pref = rng(0).dirichlet([cfg.alpha] * k, size=len(classes)).T
        q = quotas(pref, counts, means)

    owner = np.full(n, -1, dtype=int)
    for c in range(len(classes)):
        ids = rng(100 + c).permutation(np.flatnonzero(inv == c))
        owner[ids] = np.repeat(np.arange(k), q[:, c])
    if np.any(owner < 0):
        raise ValueError("unassigned game")

    queues = []
    for a in range(k):
        ids = list(rng(1000 + a).permutation(np.flatnonzero(owner == a)))
        if cfg.allocation == "multiphase":
            # 3-phase task shift across the run: early simple -> mid heat/cool/clean -> late Pick2.
            phase = {"Pick": 0, "Look": 0, "Clean": 1, "Heat": 1, "Cool": 1, "Pick2": 2}
            p_rng = rng(2000 + a)
            ids.sort(key=lambda idx: (phase.get(games[idx]["task"], 1), float(p_rng.random())))
        elif cfg.burst_class is not None:
            # Cluster burst_class near the middle 30-55% of each agent's queue for conflict spikes.
            b_ids = [idx for idx in ids if games[idx]["task"] == cfg.burst_class]
            o_ids = [idx for idx in ids if games[idx]["task"] != cfg.burst_class]
            cut = int(0.35 * len(o_ids))
            ids = o_ids[:cut] + b_ids + o_ids[cut:]
        queues.append([games[idx] for idx in ids])

    class_dist = {
        str(c): int(cnt) for c, cnt in zip(classes, counts)
    }
    p_all = counts / counts.sum()
    tvs = []
    for a in range(k):
        rt = max(1, q[a].sum())
        tvs.append(float(0.5 * np.sum(np.abs(q[a] / rt - p_all))))
    meta = dict(
        classes=classes.tolist(),
        counts=class_dist,
        quotas=q.tolist(),
        row_totals=[int(q[a].sum()) for a in range(k)],
        mean_tv=float(np.mean(tvs)),
        tier_names=[t.name for t in agent_tiers],
        allocation=cfg.allocation,
        alpha=cfg.alpha,
    )
    return queues, meta


def _episode_timing(game, agent, cfg, rng, server_version):
    """Sample realistic compute, env, TTT, idle, and downlink durations for one episode."""
    online_now = is_offline(agent, 0) is None  # overwritten by caller with actual start time
    _ = online_now
    p_tok = game["prefill_kv"] if cfg.kv_cache else game["prefill_full"]
    d_tok = game["decode_tokens"]
    base_compute_ms = 1000.0 * (
        p_tok / agent.tier.eff_prefill_tps + d_tok / agent.tier.eff_decode_tps
    )
    jitter = float(rng.uniform(*cfg.compute_jitter))
    compute_ms = max(1, int(round(base_compute_ms * jitter)))
    env_s_total = sum(rng.uniform(*cfg.env_step_s) for _ in range(game["num_steps"]))
    env_ms = max(0, int(round(env_s_total * 1000.0)))
    ttt_ms = 0
    if cfg.include_ttt and game["success"] and game["action_tokens"] > 0:
        raw_ttt = agent.tier.ttt_anchor_ms * (game["action_tokens"] / agent.tier.ttt_ref_tokens)
        raw_ttt = max(200.0, raw_ttt * (1.0 + game["replay_tokens"] / 50000.0))
        ttt_ms = max(1, int(round(raw_ttt * float(rng.uniform(0.9, 1.15)))))
    idle_ms = max(0, int(round(float(rng.uniform(*cfg.idle_s)) * 1000.0)))
    _ = server_version
    return compute_ms, env_ms, ttt_ms, idle_ms


def simulate_realistic(games, cfg, tiers=DEFAULT_TIERS):
    """Run one deterministic realistic discrete-event simulation on real ALFWorld traces."""
    agent_tiers = assign_tiers(cfg.k_agents, cfg.tier_ratios, tiers)
    queues, part_meta = partition_games(games, agent_tiers, cfg)
    agents = [
        AgentState(agent_id=i + 1, tier=agent_tiers[i], queue=deque(queues[i]))
        for i in range(cfg.k_agents)
    ]

    rng = np.random.default_rng([cfg.seed, 9001, cfg.k_agents, len(games)])
    # Estimate horizon from slowest/average nominal load so offline windows hit active execution.
    est_loads = [
        sum(nominal_episode_ms(g, a.tier, cfg) for g in a.queue)
        + len(a.queue) * 500.0 * sum(cfg.idle_s)
        for a in agents
    ]
    est_horizon_ms = int(max(est_loads) * 1.12)
    build_offline_windows(agents, est_horizon_ms, cfg, rng)

    # Event tuple: (time_ms, kind_order, tie_seq, kind, payload)
    # kind_order guarantees causality at equal timestamps:
    # 0=commit, 1=uplink_free, 2=finish, 3=reconnect, 4=launch
    heap = []
    seq_counter = 0

    def push(t_ms, kind_order, kind, payload):
        nonlocal seq_counter
        seq_counter += 1
        heappush(heap, (int(t_ms), kind_order, seq_counter, kind, payload))

    server_version = 0
    episodes = []
    commits = []
    transfers = []
    pull_events = []
    sync_buffer = []

    def schedule_reconnects():
        for a in agents:
            for _, end_ms in a.offline_windows:
                push(end_ms, 3, "reconnect", a.agent_id)

    def try_start_uplink(a, now_ms):
        """Send queued packets sequentially over the agent's bandwidth when online."""
        if not a.outbox or now_ms < a.uplink_busy_until:
            return
        if is_offline(a, now_ms) is not None:
            return
        pkt = a.outbox.popleft()
        rtt = float(rng.uniform(*a.tier.rtt_ms_range))
        jit = float(rng.uniform(*cfg.bw_jitter))
        tx_ms = transfer_ms(cfg.uplink_bytes, a.tier.bw_mbps, rtt, jit)
        arrive_ms = now_ms + tx_ms
        # Check if node drops offline mid-transmission; if so, retry at reconnection.
        off_end = is_offline(a, arrive_ms)
        if off_end is not None:
            a.outbox.appendleft(pkt)
            a.uplink_busy_until = off_end
            return
        a.uplink_busy_until = arrive_ms
        pkt.update(tx_start_ms=now_ms, upload_ms=tx_ms, arrive_ms=arrive_ms)
        transfers.append(dict(
            agent=a.agent_id, tier=a.tier.name, packet_id=pkt["packet_id"],
            direction="up", bytes=cfg.uplink_bytes, start_ms=now_ms, end_ms=arrive_ms,
        ))
        push(arrive_ms, 0, "commit", pkt)
        push(arrive_ms, 1, "uplink_free", a.agent_id)

    def launch_agent(a, now_ms):
        if not a.queue or a.inflight_job is not None:
            return
        game = a.queue.popleft()
        seq = len([e for e in episodes if e["agent"] == a.agent_id]) + 1
        # Pull incremental delta only when online AND server has a newer version.
        dl_ms = 0
        pulled_from = a.cached_version
        if is_offline(a, now_ms) is None and server_version > a.cached_version:
            rtt = float(rng.uniform(*a.tier.rtt_ms_range))
            jit = float(rng.uniform(*cfg.bw_jitter))
            dl_ms = transfer_ms(cfg.downlink_bytes, a.tier.bw_mbps, rtt, jit)
            a.cached_version = server_version
            pull_events.append(dict(
                agent=a.agent_id, tier=a.tier.name, start_ms=now_ms, end_ms=now_ms + dl_ms,
                bytes=cfg.downlink_bytes, old_v=pulled_from, new_v=server_version,
            ))
            transfers.append(dict(
                agent=a.agent_id, tier=a.tier.name, packet_id=f"PULL-A{a.agent_id}-{seq}",
                direction="down", bytes=cfg.downlink_bytes, start_ms=now_ms, end_ms=now_ms + dl_ms,
            ))
        base_v = a.cached_version
        was_offline_at_start = is_offline(a, now_ms) is not None
        compute_ms, env_ms, ttt_ms, idle_ms = _episode_timing(game, a, cfg, rng, server_version)
        exec_start = now_ms + dl_ms
        exec_finish = exec_start + compute_ms + env_ms + ttt_ms
        job = dict(
            agent=a.agent_id, tier=a.tier.name, seq=seq, game=game["game"], task=game["task"],
            success=bool(game["success"]), num_steps=game["num_steps"],
            prefill_tokens=game["prefill_kv"] if cfg.kv_cache else game["prefill_full"],
            decode_tokens=game["decode_tokens"],
            action_tokens=game["action_tokens"],
            launch_ms=now_ms, download_ms=dl_ms, start_ms=exec_start,
            compute_ms=compute_ms, env_ms=env_ms, ttt_ms=ttt_ms, idle_ms=idle_ms,
            finish_ms=exec_finish, base=base_v, server_v_at_start=server_version,
            offline_at_start=was_offline_at_start,
        )
        a.inflight_job = job
        push(exec_finish, 2, "finish", job)

    def apply_commit(pkt, now_ms):
        nonlocal server_version
        before = server_version
        server_version += 1
        tau = before - pkt["base"]
        rec = dict(
            version=server_version, before=before, commit_ms=now_ms,
            agent=pkt["agent"], tier=pkt["tier"], packet_id=pkt["packet_id"],
            task=pkt["task"], base=pkt["base"], tau_commit=tau,
            finish_ms=pkt["finish_ms"], tx_start_ms=pkt["tx_start_ms"],
            upload_ms=pkt["upload_ms"], queue_wait_ms=pkt["tx_start_ms"] - pkt["finish_ms"],
            was_offline_buffered=pkt["offline_at_finish"],
        )
        commits.append(rec)

    if cfg.mode == "async":
        schedule_reconnects()
        for a in agents:
            launch_agent(a, 0)
        while heap:
            now_ms, _, _, kind, payload = heappop(heap)
            if kind == "commit":
                apply_commit(payload, now_ms)
            elif kind == "uplink_free":
                a = agents[payload - 1]
                try_start_uplink(a, now_ms)
            elif kind == "reconnect":
                a = agents[payload - 1]
                try_start_uplink(a, now_ms)
            elif kind == "finish":
                job = payload
                a = agents[job["agent"] - 1]
                a.inflight_job = None
                a.last_finish_ms = now_ms
                off_end = is_offline(a, now_ms)
                job["offline_at_finish"] = off_end is not None
                job["valid"] = bool(job["success"] and job["action_tokens"] > 0)
                episodes.append(job)
                if job["valid"]:
                    pkt = dict(
                        packet_id=f"A{a.agent_id}-{job['seq']}",
                        agent=a.agent_id, tier=a.tier.name, task=job["task"],
                        base=job["base"], finish_ms=now_ms,
                        offline_at_finish=off_end is not None,
                    )
                    a.outbox.append(pkt)
                    try_start_uplink(a, now_ms)
                if a.queue:
                    push(now_ms + job["idle_ms"], 4, "launch", a.agent_id)
            elif kind == "launch":
                launch_agent(agents[payload - 1], now_ms)
        if any(a.outbox for a in agents):
            raise RuntimeError("unflushed offline packets remain at end of simulation")
    elif cfg.mode == "sync":
        # Active-node synchronous barrier (docs/2026-12-18.md §三.2):
        # each round waits for all agents that still have a task in queue to finish & upload.
        now_ms = 0
        while any(a.queue for a in agents):
            active = [a for a in agents if a.queue]
            round_jobs = []
            round_end = now_ms
            for a in active:
                launch_agent(a, now_ms)
                job = a.inflight_job
                a.inflight_job = None
                # Pop the scheduled event not used in sync mode by ignoring heap.
                tx_ms = 0
                if job["success"] and job["action_tokens"] > 0:
                    rtt = float(rng.uniform(*a.tier.rtt_ms_range))
                    jit = float(rng.uniform(*cfg.bw_jitter))
                    tx_ms = transfer_ms(cfg.uplink_bytes, a.tier.bw_mbps, rtt, jit)
                    sync_buffer.append(dict(
                        packet_id=f"A{a.agent_id}-{job['seq']}",
                        agent=a.agent_id, tier=a.tier.name, task=job["task"],
                        base=job["base"], finish_ms=job["finish_ms"],
                        tx_start_ms=job["finish_ms"], upload_ms=tx_ms,
                        offline_at_finish=False,
                    ))
                end_a = job["finish_ms"] + tx_ms
                round_end = max(round_end, end_a)
                job["offline_at_finish"] = False
                job["valid"] = bool(job["success"] and job["action_tokens"] > 0)
                round_jobs.append(job)
                a.last_finish_ms = end_a
            for j in round_jobs:
                episodes.append(j)
            for pkt in sync_buffer:
                apply_commit(pkt, round_end)
            sync_buffer.clear()
            # All agents receive the synced version at round_end (barrier).
            for a in agents:
                a.cached_version = server_version
            now_ms = round_end
            heap.clear()
    else:
        raise ValueError(f"unknown mode: {cfg.mode}")

    # Summary statistics
    episodes.sort(key=lambda e: (e["finish_ms"], e["agent"], e["seq"]))
    commits.sort(key=lambda c: (c["commit_ms"], c["version"]))
    agent_ends = [max((e["finish_ms"] for e in episodes if e["agent"] == a.agent_id), default=0)
                  for a in agents]
    budget_ms = max(agent_ends)
    total_wall_ms = max(
        budget_ms,
        max((c["commit_ms"] for c in commits), default=0),
    )
    taus = sorted(c["tau_commit"] for c in commits) if commits else [0]
    by_tier_tau = defaultdict(list)
    by_task_tau = defaultdict(list)
    for c in commits:
        by_tier_tau[c["tier"]].append(c["tau_commit"])
        by_task_tau[c["task"]].append(c["tau_commit"])
    summary = dict(
        mode=cfg.mode,
        k_agents=cfg.k_agents,
        n_games=len(games),
        kv_cache=cfg.kv_cache,
        include_ttt=cfg.include_ttt,
        disconnect_frac=cfg.disconnect_frac,
        allocation=cfg.allocation,
        alpha=cfg.alpha,
        budget_ms=budget_ms,
        total_wall_ms=total_wall_ms,
        budget_min=round(budget_ms / 60000.0, 2),
        total_wall_min=round(total_wall_ms / 60000.0, 2),
        n_commits=len(commits),
        final_version=server_version,
        agent_ends_ms=agent_ends,
        t1_over_tk=round(min(agent_ends) / max(1, budget_ms), 4),
        solo_tail_frac=round((budget_ms - sorted(agent_ends)[-2]) / max(1, budget_ms), 4),
        tau_min=taus[0],
        tau_median=float(np.median(taus)),
        tau_p90=float(np.percentile(taus, 90)),
        tau_max=taus[-1],
        tau_mean=round(float(np.mean(taus)), 2),
        tau_ge_50=sum(t >= 50 for t in taus),
        offline_buffered_commits=sum(c["was_offline_buffered"] for c in commits),
        by_tier_tau={
            k: dict(n=len(v), med=float(np.median(v)), p90=float(np.percentile(v, 90)),
                    max=max(v), mean=round(float(np.mean(v)), 2))
            for k, v in sorted(by_tier_tau.items())
        },
        by_task_tau={
            k: dict(n=len(v), med=float(np.median(v)), p90=float(np.percentile(v, 90)),
                    max=max(v), mean=round(float(np.mean(v)), 2))
            for k, v in sorted(by_task_tau.items())
        },
        offline_windows={
            str(a.agent_id): a.offline_windows for a in agents if a.offline_windows
        },
        by_tier_commit_counts=dict(Counter(c["tier"] for c in commits)),
        partition=part_meta,
    )
    return dict(
        summary=summary,
        episodes=episodes,
        commits=commits,
        transfers=transfers,
        pulls=pull_events,
    )
