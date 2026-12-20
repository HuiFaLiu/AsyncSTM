"""Protocol 11 production clock, adapted from docs/verification/dual_timeline/plan.py."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cost_ms(prefill, decode, update_ms, profile):
    p, d = float(profile["prefill_tps"]), float(profile["decode_tps"])
    if (not np.isfinite([p, d, prefill, decode, update_ms]).all()
            or min(p, d) <= 0 or min(prefill, decode, update_ms) < 0):
        raise ValueError("Invalid throughput, tokens or update time")
    total = 1000 * (prefill/p + decode/d) + update_ms
    if total <= 0:
        raise ValueError("Each task must consume positive time")
    return max(1, int(round(total)))


def get_costs(ids, trace, profiles):
    def keyed(rows):
        out = {row["game"]: row for row in rows}
        if len(out) != len(rows) or not out or any("/train/" in x or x.startswith("/")
                                                  or ".." in x.split("/") or not x for x in out):
            raise ValueError("Expected unique nonempty train-relative IDs")
        return out

    known, refs = keyed(ids), keyed(trace)
    if known.keys() != refs.keys() or any(known[g]["task"] != refs[g]["task"] for g in known):
        raise ValueError("Reference IDs or labels do not match the training manifest")
    if len(profiles) < 2 or any(not h["tier"].strip() for h in profiles):
        raise ValueError("At least two named device profiles required")
    games = sorted(known)
    labels = np.array([known[g]["task"] for g in games])
    matrix = np.array([[cost_ms(int(refs[g]["prefill_tokens"]), int(refs[g]["decode_tokens"]),
                                float(refs[g]["update_ms_" + h["tier"]]), h)
                        for g in games] for h in profiles], dtype=np.int64)
    if np.all(matrix == matrix[0]):
        raise ValueError("Device profiles give identical costs for every game")
    return games, labels, matrix


def quotas(pref, counts, means):
    """Scale each row of a positive preference matrix, preserving class totals."""
    def table(x):
        w = pref * np.exp(np.r_[x, 0.])[:, None]
        return counts * w / w.sum(axis=0)

    def error(x):
        loads = (table(x) * means).sum(axis=1)
        return np.log(loads[:-1] / loads[-1])

    opt = least_squares(error, np.zeros(len(means)-1), bounds=(-50, 50),
                        gtol=1e-12, ftol=1e-12, xtol=1e-12)
    if not opt.success or np.max(np.abs(error(opt.x))) > 1e-6:
        raise ValueError("Continuous workload balancing failed; inspect class preferences")
    x = table(opt.x)
    q = np.floor(x).astype(int)
    for c, left in enumerate(counts - q.sum(0)):
        q[np.argsort(-(x - q)[:, c], kind="stable")[:left], c] += 1
    if not np.array_equal(q.sum(0), counts) or min(q.sum(1)) == 0:
        raise ValueError("Infeasible rounded quotas")
    return q


def compile_plan(games, labels, costs, seed=0, alpha=.5, allocation="by_class"):
    k, n = costs.shape
    if len(games) != n or n != len(labels) or len(set(games)) != n or min(k, n) < 2:
        raise ValueError("Invalid task or device count")
    if alpha <= 0 or np.any(costs <= 0):
        raise ValueError("Expected positive alpha and costs")
    rng = lambda i: np.random.default_rng([seed, i])
    classes, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    means = np.array([costs[:, inv == j].mean(axis=1) for j in range(len(classes))]).T
    pref = rng(0).dirichlet([alpha]*k, size=len(classes)).T
    # Only the allocation objective changes. The clock always uses per-game costs.
    objectives = {
        "equal": np.ones_like(means),
        "speed": np.broadcast_to(costs.mean(axis=1, keepdims=True), means.shape),
        "by_class": means,
    }
    q = quotas(pref, counts, objectives[allocation])
    owner = np.full(n, -1)
    for c in range(len(classes)):
        ids = rng(100+c).permutation(np.flatnonzero(inv == c))
        owner[ids] = np.repeat(np.arange(k), q[:, c])
    if np.any(owner < 0):
        raise ValueError("Unassigned task")
    start, end, position = np.zeros((3, n), dtype=np.int64)
    for j in range(k):
        ids = rng(1000+j).permutation(np.flatnonzero(owner == j))
        end[ids] = np.cumsum(costs[j, ids])
        start[ids] = end[ids] - costs[j, ids]
        position[ids] = np.arange(1, len(ids)+1)
    tie_key = rng(3).permutation(n)
    order = np.lexsort((tie_key, end))
    pulls = np.searchsorted(end[order], start[order], side="right")
    budget = int(end.max())
    rows = [dict(event=i+1, agent=int(owner[j])+1, seq=int(position[j]), game=games[j],
                 task=str(labels[j]), start_ms=int(start[j]), finish_ms=int(end[j]),
                 tie_key=int(tie_key[j]), pull_after_event=int(pulls[i]))
            for i, j in enumerate(order)]
    hist = np.zeros((5, k), dtype=int)
    np.add.at(hist, ((5*end-1)//budget, owner), 1)
    meta = dict(seed=seed, alpha=alpha, allocation=allocation,
                classes=classes.tolist(), counts=counts.tolist(),
                class_mean_ms=means.tolist(), preference=pref.tolist(), quotas=q.tolist(),
                expected_end_ms=(q*means).sum(1).tolist(),
                actual_ref_end_ms=[int(end[owner == j].max()) for j in range(k)],
                budget_ms=budget, cut_ms=[budget*j//5 for j in range(1, 6)],
                per_fifth_counts=hist.tolist(), completed_at_cut=hist.sum(1).cumsum().tolist())
    return rows, meta
