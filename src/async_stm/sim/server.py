"""Immutable fp32 model versions. Only decoded updates that arrived may enter history."""
import hashlib
import math

import torch

from async_stm.client.action_stm import decode, norm


def fingerprint(state):
    h = hashlib.sha256()
    for k, w in sorted(state.items()):
        h.update(str((k, tuple(w.shape), w.dtype)).encode())
        h.update(w.detach().contiguous().cpu().numpy())
    return h.hexdigest()


def history_step(previous, factors, rank=64):
    """Truncated input-side spectrum with forgetting, using thin factors."""
    a, b = (x.float() for x in factors)
    _, r = torch.linalg.qr(a, mode="reduced")
    block = b.T @ r.T
    if previous is not None:
        q, s = previous
        block = torch.cat([q * (s * math.sqrt(.97)), block], dim=1)
    u, s, _ = torch.linalg.svd(block, full_matrices=False)
    keep = min(rank, int((s > s[0]*1e-6).sum()))
    return u[:, :keep].contiguous(), s[:keep].clone()


class Server:
    def __init__(self, method, zero):
        if method not in ("frozen", "add", "stale", "local", "fedasync", "sync",
                          "buffer", "direction", "matched"):
            raise ValueError("unknown method")
        if not zero or any(w.dtype != torch.float32 or torch.count_nonzero(w)
                           for w in zero.values()):
            raise ValueError("require zero fp32 initial state")
        self.method = method
        self.device = next(iter(zero.values())).device
        self.initial = (0, fingerprint(zero), zero)
        self.states = {}
        self.history = {}
        self.seen = set()

    def read(self, agent):
        return self.states.get(agent if self.method == "local" else 0, self.initial)

    @torch.no_grad()
    def commit(self, agent, group, now):
        version, before_hash, before = self.read(agent)
        mode = self.method
        if mode == "frozen" or not group or (len(group) > 1 and mode not in ("buffer", "sync")):
            raise ValueError("invalid group")
        ids = {ev["packet_id"] for ev, _, _ in group}
        if len(ids) != len(group) or ids & self.seen:
            raise ValueError("duplicate packet")
        delta = None
        for ev, packet, pulled in group:
            if ev["finish_ms"] > now or not 0 <= ev["base"] <= version:
                raise ValueError("future update")
            if set(packet) != set(before) or (mode == "local" and ev["agent"] != agent):
                raise ValueError("wrong recipient or layers")
            for k, (a, b) in packet.items():
                if (a.ndim != 2 or b.ndim != 2 or not 0 < a.shape[1] == b.shape[0] <= 16
                        or a.dtype != torch.float16 or b.dtype != torch.float16
                        or before[k].shape != (a.shape[0], b.shape[1])):
                    raise ValueError("invalid payload")
            d = decode(packet, self.device)
            size = norm(d.values())
            if not math.isfinite(size) or size == 0:
                raise ValueError("empty or nonfinite packet")
            if delta is None:
                delta = d
            else:
                for k in d:
                    delta[k].add_(d[k])
        alpha = .5 / len(group)
        diag = dict(before_hash=before_hash, packet_count=len(group))
        if mode in ("stale", "fedasync", "direction", "matched"):
            tau = version - ev["base"]
            decay = 1 / (1 + .1*tau)
            if mode == "fedasync":
                if fingerprint(pulled) != ev["state_hash"]:
                    raise ValueError("incorrect start weights")
                delta = {k: d + (pulled[k]-before[k]) for k, d in delta.items()}
                alpha *= decay
            elif mode == "stale":
                alpha *= decay
            else:
                direction, energies = {}, {}
                for k, d in delta.items():
                    if k in self.history:
                        q, _ = self.history[k]
                        parallel = (d @ q) @ q.T
                        energies[k] = parallel.norm().item()**2
                        direction[k] = decay**.3*d + (decay-decay**.3)*parallel
                    else:
                        energies[k] = 0.
                        direction[k] = decay**.3*d
                diag.update(cold=not self.history, coverage=sum(energies.values())/size**2,
                            decay=decay)
                if mode == "direction":
                    delta = direction
                else:
                    alpha *= norm(direction.values()) / size
        step = {k: w*alpha for k, w in delta.items()}
        state = {k: w + step[k] for k, w in before.items()}
        sn = norm(state.values())
        if not math.isfinite(sn):
            raise FloatingPointError("invalid global state")
        state_hash = fingerprint(state)
        if mode in ("direction", "matched"):
            self.history = {
                k: history_step(self.history.get(k), tuple(t.to(self.device) for t in pair))
                for k, pair in packet.items()
            }
            diag["history_rank"] = {k: len(s) for k, (_, s) in self.history.items()}
        self.seen.update(ids)
        self.states[agent] = version+1, state_hash, state
        return dict(diag, multiplier=alpha, step_norm=norm(step.values()), state_norm=sn)
