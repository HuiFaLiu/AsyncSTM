"""Single-process virtual time. The worker never sees the reference clock or future jobs."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True)
class Start:
    agent: int
    seq: int
    game: str
    task: str
    start_ms: int
    base: int
    state_hash: str


def simulate(rows, clock, method, server, worker, snapshot):
    """Seal results at launch. Only arrivals can mutate the server.

    worker(start, immutable_weights) -> (metrics, packet_or_None, dynamic_ms)
    server.read(agent) -> (version, hash, immutable_weights)
    server.commit(agent, group, time_ms) -> commit record
    snapshot(cut_record, immutable_weights) persists only committed weights.
    """
    if clock not in ("F", "D") or not rows:
        raise ValueError("invalid clock or empty schedule")
    queues = defaultdict(deque)
    for key in ("game", "tie_key"):
        if len(set(r[key] for r in rows)) != len(rows):
            raise ValueError("duplicate " + key)
    ends = Counter()
    for r in sorted(rows, key=lambda r: (r["agent"], r["seq"])):
        a = r["agent"]
        if (r["seq"] != len(queues[a])+1 or r["start_ms"] != ends[a]
                or r["finish_ms"] <= ends[a]):
            raise ValueError("invalid F queue")
        ends[a] = r["finish_ms"]
        queues[a].append(r)
    budget = max(ends.values())
    deadlines = deque((i*budget//5, i*20) for i in range(6))
    episodes, commits, cuts = [], [], []
    flights, buffer = [], []
    last = Counter()
    local = method == "local"

    def save(ms, pct):
        for a in (list(queues) if local else [0]):
            v, h, weights = server.read(a)
            items = [x for x in episodes if not a or x["agent"] == a]
            cut = dict(percent=pct, cut_ms=ms, agent=a, version=v, state_hash=h,
                       commit_ms=last[a], completed=len(items),
                       successes=sum(x["success"] for x in items),
                       packets=sum(x["valid"] for x in items), buffered=len(buffer),
                       inflight=sum(not a or e[2].agent == a for e in flights))
            snapshot(cut, weights)
            cuts.append(cut)

    def launch(a, now):
        if not queues[a]:
            return
        r = queues[a].popleft()
        v, h, weights = server.read(a)
        job = Start(a, r["seq"], r["game"], r["task"], now, v, h)
        info, packet, ms = worker(job, weights)
        if clock == "F":
            ms = r["finish_ms"] - r["start_ms"]
            if method != "sync" and now != r["start_ms"]:
                raise ValueError("F schedule drift")
        if type(ms) is not int or ms <= 0:
            raise ValueError("invalid duration")
        if packet is not None and (not info["success"] or method == "frozen"):
            raise ValueError("ineligible packet")
        heappush(flights, (now+ms, r["tie_key"], job, info, packet,
                           weights if method == "fedasync" else None))

    def flush(now):
        if not buffer:
            return
        a = buffer[0][0]["agent"] if local else 0
        pre = server.read(a)[0]
        detail = server.commit(a, buffer, now)
        after, h, _ = server.read(a)
        if after != pre+1:
            raise ValueError("non-unit commit")
        last[a] = now
        members = []
        for event, _, _ in buffer:
            event.update(accepted=True, commit_ms=now, tau_commit=pre-event["base"],
                         version_after=after)
            members.append({k: event[k] for k in (
                "packet_id", "agent", "game", "finish_ms", "base", "tau_arr", "tau_commit")})
        commits.append(dict(agent=a, commit_ms=now, before=pre, after=after, members=members,
                            state_hash=h, **detail))
        buffer.clear()

    while deadlines and deadlines[0][0] == 0:
        save(*deadlines.popleft())
    for a in queues:
        launch(a, 0)
    while flights:
        now = flights[0][0]
        while deadlines and deadlines[0][0] < now:
            save(*deadlines.popleft())
        released = []
        while flights and flights[0][0] == now:
            _, tie, job, info, packet, pulled = heappop(flights)
            a = job.agent
            version = server.read(a)[0]
            event = dict(**vars(job), **info, finish_ms=now, tie_key=tie, arrival_version=version,
                         age_ms=now-job.start_ms, valid=packet is not None, accepted=False,
                         tau_arr=version-job.base if packet is not None else None,
                         packet_id=f"A{a}-{job.seq}" if packet is not None else None)
            episodes.append(event)
            if packet is not None:
                buffer.append((event, packet, pulled))
                if method != "sync" and (method != "buffer" or len(buffer) == 3):
                    flush(now)
            released.append(a)
        barrier = method == "sync" and not flights
        if barrier or (not flights and not any(queues.values())):
            flush(now)
        while deadlines and deadlines[0][0] == now:
            save(*deadlines.popleft())
        if barrier:
            released = list(queues)
        if method != "sync" or barrier:
            for a in released:
                launch(a, now)
    while deadlines:
        save(*deadlines.popleft())
    if buffer or len(episodes) != len(rows):
        raise RuntimeError("incomplete run")
    save(now, "end")
    return episodes, commits, cuts
