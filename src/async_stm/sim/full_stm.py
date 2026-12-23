"""Full pure-STM client gating & cloud merging (NO LTM, NO LoRA, NO Q_L, NO failure penalty).

Implements the pure-STM components specified in docs/02_method_spec.md section 3:
- Module 1 (client): multiplicative novelty/norm value gate V_k, update_norm_cap safety clamp,
  randomized low-rank SVD packing reusing top-r_sub right singular vectors + singular values.
- Module 2 (cloud): H=128 low-rank net-delta ring buffer (r_hist=32, CPU fp16 ~0.37 GB for Qwen7B),
  global version drift subtraction, and value-protected staleness decay W_k.
- Module 3 (cloud): zero-branch cold start Q_G, nullspace direct write + CAPA_OverlapCap on overlap
  only, overlap-weighted two-layer coupling rho_couple, and energy-filtered forgetting incremental
  SVD (gamma_c=0.97, max_rank=64, periodic QR re-orthogonalization).
"""
import math

import torch

from async_stm.client.action_stm import decode, norm

from .server import fingerprint

SUPPORTED_METHODS = ("frozen", "local", "add", "stale", "asyncstm", "matched")


def _safe_svd_lowrank(matrix, q, niter=3):
    try:
        return torch.svd_lowrank(matrix, q=q, niter=niter)
    except torch._C._LinAlgError:
        u, s, vh = torch.linalg.svd(matrix.cpu(), full_matrices=False)
        return u.to(matrix.device), s.to(matrix.device), vh.T.to(matrix.device)


def _safe_small_svd(matrix):
    try:
        return torch.linalg.svd(matrix, full_matrices=False)
    except torch._C._LinAlgError:
        u, s, vh = torch.linalg.svd(matrix.cpu(), full_matrices=False)
        return u.to(matrix.device), s.to(matrix.device), vh.to(matrix.device)


@torch.no_grad()
def apply_update_norm_cap(delta, max_norm=0.05, eps=1e-8):
    """Clamp total Frobenius norm of delta without mutating keys."""
    total = norm(delta.values())
    if max_norm > 0.0 and total > max_norm:
        scale = max_norm / (total + eps)
        return {k: w * scale for k, w in delta.items()}, max_norm, True
    return delta, total, False


@torch.no_grad()
def overlap_and_value(delta, q_g=None, eta_norm=0.015, s_qual=1.0, tau_gate=0.40, eps=1e-12):
    """Compute overlap against cached Q_G and multiplicative calibrated gate V_k (pure STM)."""
    total_norm = norm(delta.values())
    if total_norm < 1e-7 or s_qual <= 0.0:
        return dict(
            overlap_k=0.0,
            norm=total_norm,
            norm_score=0.0,
            v_k=0.0,
            passed=False,
            reason="tiny_norm" if total_norm < 1e-7 else "nonpositive_qual",
        )
    overlaps = []
    for k, dw in delta.items():
        if q_g and k in q_g and q_g[k].shape[1] > 0:
            q = q_g[k].to(dw.device, torch.float32)
            proj = (dw.float() @ q) @ q.T
            ov = float((proj ** 2).sum().item()) / (float((dw.float() ** 2).sum().item()) + eps)
            overlaps.append(min(1.0, max(0.0, ov)))
        else:
            overlaps.append(0.0)
    overlap_k = sum(overlaps) / len(overlaps)
    norm_score = min(1.0, max(0.0, total_norm / eta_norm))
    v_k = float(s_qual) * (0.25 + 0.25 * norm_score + 0.50 * (1.0 - overlap_k))
    passed = v_k >= tau_gate
    return dict(
        overlap_k=overlap_k,
        norm=total_norm,
        norm_score=norm_score,
        v_k=v_k,
        passed=passed,
        reason="ok" if passed else "below_tau_gate",
    )


@torch.no_grad()
def pack_with_basis(delta, seed, rank=16, r_sub=8, niter=3):
    """Randomized truncated SVD returning fp16 factors + reused top-r_sub singular values."""
    packet, s_sub = {}, {}
    device = next(iter(delta.values())).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for k, matrix in sorted(delta.items()):
            if not matrix.isfinite().all():
                raise FloatingPointError("nonfinite residual")
            r = min(*matrix.shape, rank)
            q = min(*matrix.shape, 2 * r)
            u, s, v = _safe_svd_lowrank(matrix.float(), q=q, niter=niter)
            a = (u[:, :r] * s[:r]).half()
            b = v[:, :r].T.contiguous().half()
            if not (a.isfinite().all() and b.isfinite().all()):
                raise FloatingPointError("nonfinite payload")
            packet[k] = (a.contiguous().cpu(), b.contiguous().cpu())
            rs = min(r_sub, r)
            s_sub[str(k)] = [float(x) for x in s[:rs].detach().cpu().tolist()]
    return packet, s_sub


@torch.no_grad()
def incremental_svd_update(q_g, s_g, u_k, s_k, gamma_c=0.97, max_rank=64):
    """Energy-filtered incremental SVD for covariance C <- gamma_c * C + U_k diag(s_k^2) U_k^T."""
    parts = []
    if q_g.shape[1] > 0:
        parts.append(q_g.float() * ((gamma_c ** 0.5) * s_g.float()).unsqueeze(0))
    if u_k is not None and u_k.shape[1] > 0:
        parts.append(u_k.float() * s_k.float().unsqueeze(0))
    if not parts:
        return q_g.new_zeros((q_g.shape[0], 0)), s_g.new_zeros((0,))
    m_cat = torch.cat(parts, dim=1)
    q_qr, r_qr = torch.linalg.qr(m_cat, mode="reduced")
    u_small, s_new, _ = _safe_small_svd(r_qr)
    if s_new.numel() == 0 or float(s_new[0]) <= 1e-8:
        return q_g.new_zeros((q_g.shape[0], 0)), s_new.new_zeros((0,))
    tol = max(1e-7, 1e-5 * float(s_new[0]))
    keep = min(max_rank, int((s_new > tol).sum().item()))
    return (q_qr @ u_small[:, :keep]).contiguous(), s_new[:keep].contiguous()


@torch.no_grad()
def capa_overlap_merge_capped(w_g_para, dw_k_para, step_scale, max_para_norm=2.5, eps=1e-8):
    """CAPA reverse-conflict clip + damped add + overlap-only trust-region norm cap."""
    norm_g = torch.linalg.norm(w_g_para)
    norm_k = torch.linalg.norm(dw_k_para)
    if norm_k < 1e-7:
        w_para_new = w_g_para
    elif norm_g < 1e-7:
        w_para_new = w_g_para + step_scale * dw_k_para
    else:
        dot_gk = torch.sum(w_g_para * dw_k_para)
        if dot_gk < 0.0:
            dw_clean = dw_k_para - (dot_gk / (norm_g ** 2 + eps)) * w_g_para
        else:
            dw_clean = dw_k_para
        w_para_new = w_g_para + step_scale * dw_clean
    norm_new = torch.linalg.norm(w_para_new)
    if max_para_norm > 0.0 and norm_new > max_para_norm:
        w_para_new = w_para_new * (max_para_norm / (norm_new + eps))
    return w_para_new


@torch.no_grad()
def _compress_diff(diff, rank=32):
    """Compress net global delta Δ_v into CPU fp16 low-rank factors for H=128 ring buffer."""
    out = {}
    for k, m in sorted(diff.items()):
        r = min(*m.shape, rank)
        q = min(*m.shape, r + 8)
        u, s, v = _safe_svd_lowrank(m.float(), q=q, niter=2)
        a = (u[:, :r] * s[:r]).half().contiguous().cpu()
        b = v[:, :r].T.contiguous().half().cpu()
        out[k] = (a, b)
    return out


class FullSTMServer:
    """Immutable-version pure-STM server keeping tensors on CPU to protect GPU VRAM."""

    def __init__(
        self,
        method,
        zero,
        compute_device="cpu",
        h_buf=128,
        r_hist=32,
        zeta_max=0.8,
        tau_0=10.0,
        alpha_tau=0.1,
        beta_min=0.3,
        beta_max=1.0,
        eta_perp=0.50,
        eta_para=0.35,
        max_para_norm=2.5,
        gamma_c=0.97,
        max_rank=64,
        r_sub=8,
        reorth_every=50,
    ):
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"unsupported method: {method}")
        if not zero or any(
            w.dtype != torch.float32 or torch.count_nonzero(w) for w in zero.values()
        ):
            raise ValueError("require zero fp32 initial state")
        self.method = method
        self.compute_device = torch.device(compute_device)
        cpu_zero = {k: w.detach().cpu().clone() for k, w in sorted(zero.items())}
        self.initial_state = (0, fingerprint(cpu_zero), cpu_zero)
        self.initial_q_g = {
            k: torch.zeros((w.shape[1], 0), dtype=torch.float32) for k, w in cpu_zero.items()
        }
        self.initial_s_g = {k: torch.zeros((0,), dtype=torch.float32) for k in cpu_zero}
        self.states = {}
        self.subspaces = {}  # key -> (q_g_cpu_dict, s_g_cpu_dict)
        self.history_diffs = {}  # version_idx -> {k: (a_fp16_cpu, b_fp16_cpu)}
        self.seen = set()
        self.h_buf = h_buf
        self.r_hist = r_hist
        self.zeta_max = zeta_max
        self.tau_0 = tau_0
        self.alpha_tau = alpha_tau
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.eta_perp = eta_perp
        self.eta_para = eta_para
        self.max_para_norm = max_para_norm
        self.gamma_c = gamma_c
        self.max_rank = max_rank
        self.r_sub = r_sub
        self.reorth_every = reorth_every

    def _slot(self, agent):
        return agent if self.method == "local" else 0

    def read(self, agent):
        return self.states.get(self._slot(agent), self.initial_state)

    def read_q_g(self, agent):
        return self.subspaces.get(self._slot(agent), (self.initial_q_g, self.initial_s_g))[0]

    @torch.no_grad()
    def commit(self, agent, event, packet, now):
        slot = self._slot(agent)
        version, before_hash, before_cpu = self.read(agent)
        mode = self.method
        if mode == "frozen":
            raise ValueError("frozen cannot commit")
        pid = event["packet_id"]
        if pid in self.seen:
            raise ValueError(f"duplicate packet: {pid}")
        if event["finish_ms"] > now or not 0 <= event["base"] <= version:
            raise ValueError("future update")
        if set(packet) != set(before_cpu) or (mode == "local" and event["agent"] != agent):
            raise ValueError("wrong recipient or layers")
        for k, (a, b) in packet.items():
            if (
                a.ndim != 2 or b.ndim != 2 or not 0 < a.shape[1] == b.shape[0] <= 16
                or a.dtype != torch.float16 or b.dtype != torch.float16
                or before_cpu[k].shape != (a.shape[0], b.shape[1])
            ):
                raise ValueError("invalid payload")

        dev = self.compute_device
        before = {k: w.to(dev, torch.float32) for k, w in before_cpu.items()}
        d = decode(packet, dev)
        size = norm(d.values())
        if not math.isfinite(size) or size == 0:
            raise ValueError("empty or nonfinite packet")

        tau = version - event["base"]
        diag = dict(
            before_hash=before_hash,
            packet_count=1,
            tau=tau,
            tau_exceeded_buffer=False,
            drift_removed=False,
            v_k=1.0,
            weight_k=1.0,
            rho_couple=1.0,
        )

        if mode in ("add", "local"):
            alpha = 0.5
            step = {k: w * alpha for k, w in d.items()}
            state = {k: before[k] + step[k] for k in before}
            diag["multiplier"] = alpha
        elif mode == "stale":
            decay = 1.0 / (1.0 + self.alpha_tau * tau)
            alpha = 0.5 * decay
            step = {k: w * alpha for k, w in d.items()}
            state = {k: before[k] + step[k] for k in before}
            diag["multiplier"] = alpha
            diag["decay"] = decay
        else:
            # Pure-STM Module 2 + Module 3 ("asyncstm") or norm-matched scalar ("matched")
            gate = (event.get("train") or {}).get("gate") or {}
            v_k = float(gate.get("v_k", 1.0))
            v_clip = min(1.0, max(0.0, v_k))
            beta = self.beta_max - (self.beta_max - self.beta_min) * v_clip
            weight_k = (1.0 + self.alpha_tau * tau) ** (-beta)
            diag.update(v_k=v_k, beta=beta, weight_k=weight_k)

            # Module 2: low-rank global drift subtraction over [base, version)
            dw_tilde = {k: w.clone() for k, w in d.items()}
            if tau > self.h_buf:
                diag["tau_exceeded_buffer"] = True
            elif tau > 0:
                needed = range(event["base"], version)
                if all(j in self.history_diffs for j in needed):
                    zeta = self.zeta_max * (1.0 - math.exp(-tau / self.tau_0))
                    drift_ratios = []
                    for k in sorted(before):
                        dg = torch.zeros_like(before[k])
                        for j in needed:
                            ha, hb = self.history_diffs[j][k]
                            dg.addmm_(ha.to(dev, torch.float32), hb.to(dev, torch.float32))
                        dg_norm_sq = float((dg ** 2).sum().item())
                        if dg_norm_sq > 1e-12:
                            coeff = float(torch.sum(dw_tilde[k] * dg).item()) / (dg_norm_sq + 1e-8)
                            dw_tilde[k].sub_(dg, alpha=zeta * coeff)
                            drift_ratios.append(zeta * abs(coeff))
                            diag["drift_removed"] = mode == "asyncstm"
                    diag["zeta"] = zeta
                    diag["drift_coeff_mean"] = (
                        sum(drift_ratios) / len(drift_ratios) if drift_ratios else 0.0
                    )
                else:
                    diag["tau_exceeded_buffer"] = True

            # Module 3: orthogonal split, overlap-weighted coupling, CAPA_OverlapCap, inc SVD
            q_cpu, s_cpu = self.subspaces.get(slot, (self.initial_q_g, self.initial_s_g))
            layers = sorted(before)
            w_para, w_perp, dw_para, dw_perp, c_eff, ov_vals = {}, {}, {}, {}, {}, []
            q_dev = {k: q_cpu[k].to(dev, torch.float32) for k in layers}
            s_dev = {k: s_cpu[k].to(dev, torch.float32) for k in layers}
            eps = 1e-8

            for k in layers:
                q_g = q_dev[k]
                if q_g.shape[1] > 0:
                    w_para[k] = (before[k] @ q_g) @ q_g.T
                    dw_para[k] = (dw_tilde[k] @ q_g) @ q_g.T
                else:
                    w_para[k] = torch.zeros_like(before[k])
                    dw_para[k] = torch.zeros_like(dw_tilde[k])
                w_perp[k] = before[k] - w_para[k]
                dw_perp[k] = dw_tilde[k] - dw_para[k]

                ng = torch.linalg.norm(w_para[k])
                nk = torch.linalg.norm(dw_para[k])
                ntot_sq = float((dw_tilde[k] ** 2).sum().item()) + eps
                ov_l = min(1.0, float((nk ** 2).item()) / ntot_sq)
                ov_vals.append(ov_l)
                if ng > 1e-6 and nk > 1e-6:
                    cos_l = float(
                        torch.clamp(
                            torch.sum(w_para[k] * dw_para[k]) / (ng * nk + eps), 0.0, 1.0
                        ).item()
                    )
                    c_eff[k] = (1.0 - ov_l) * 1.0 + ov_l * cos_l
                else:
                    c_eff[k] = 1.0

            rho_couple = ((0.1 + c_eff[layers[0]]) * (0.1 + c_eff[layers[1]])) ** 0.5 / 1.1
            s_sub_map = (event.get("train") or {}).get("s_sub") or {}
            cand_state, new_q, new_s, para_norms, perp_norms, hist_rank = {}, {}, {}, {}, {}, {}

            for k in layers:
                wp_new = capa_overlap_merge_capped(
                    w_para[k],
                    dw_para[k],
                    step_scale=self.eta_para * weight_k * rho_couple,
                    max_para_norm=self.max_para_norm,
                    eps=eps,
                )
                cand_state[k] = (
                    w_perp[k]
                    + wp_new
                    + (self.eta_perp * rho_couple * weight_k) * dw_perp[k]
                )
                para_norms[str(k)] = float(torch.linalg.norm(wp_new).item())
                perp_norms[str(k)] = float(torch.linalg.norm(w_perp[k]).item())

                _, b_fp16 = packet[k]
                rs = min(self.r_sub, b_fp16.shape[0])
                u_k = b_fp16[:rs, :].T.to(dev, torch.float32)
                s_list = s_sub_map.get(str(k))
                if s_list is not None and len(s_list) == rs:
                    s_k = torch.tensor(s_list, device=dev, dtype=torch.float32)
                else:
                    a_fp16, _ = packet[k]
                    s_k = torch.linalg.norm(a_fp16[:, :rs].to(dev, torch.float32), dim=0)
                q_next, s_next = incremental_svd_update(
                    q_dev[k], s_dev[k], u_k, s_k, gamma_c=self.gamma_c, max_rank=self.max_rank
                )
                if (version + 1) % self.reorth_every == 0 and q_next.shape[1] > 0:
                    q_next, _ = torch.linalg.qr(q_next, mode="reduced")
                new_q[k] = q_next.contiguous().cpu()
                new_s[k] = s_next.contiguous().cpu()
                hist_rank[str(k)] = int(s_next.numel())

            cand_step = {k: cand_state[k] - before[k] for k in layers}
            if mode == "matched":
                target_norm = norm(cand_step.values())
                matched_scale = target_norm / size
                step = {k: d[k] * matched_scale for k in layers}
                state = {k: before[k] + step[k] for k in layers}
                mult = float(matched_scale)
                diag["matched_scalar"] = mult
                diag["target_asyncstm_norm"] = float(target_norm)
            else:
                step = cand_step
                state = cand_state
                mult = self.eta_perp * rho_couple * weight_k

            self.subspaces[slot] = (new_q, new_s)
            net_diff = _compress_diff(step, rank=self.r_hist)
            self.history_diffs[version] = net_diff
            evict = version - self.h_buf
            if evict in self.history_diffs:
                del self.history_diffs[evict]
            diag.update(
                rho_couple=float(rho_couple),
                overlap_cloud=float(sum(ov_vals) / len(ov_vals)),
                para_norm=para_norms,
                perp_norm=perp_norms,
                history_rank=hist_rank,
                multiplier=mult,
            )

        sn = norm(state.values())
        if not math.isfinite(sn):
            raise FloatingPointError("invalid global state")
        step_norm = norm(step.values())
        state_cpu = {k: w.detach().cpu().contiguous() for k, w in sorted(state.items())}
        state_hash = fingerprint(state_cpu)
        self.seen.add(pid)
        self.states[slot] = (version + 1, state_hash, state_cpu)
        return dict(diag, step_norm=step_norm, state_norm=sn)
