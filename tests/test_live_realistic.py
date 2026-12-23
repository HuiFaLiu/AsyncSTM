"""Unit tests for pure-STM full_stm.py and live_realistic.py causal engine."""
from pathlib import Path

import pytest
import torch

from async_stm.sim import full_stm, live_realistic
from async_stm.sim.realistic import DEFAULT_TIERS, SimConfig


def _zero_state(d_out=16, d_in=32):
    return {
        26: torch.zeros((d_out, d_in), dtype=torch.float32),
        27: torch.zeros((d_out, d_in), dtype=torch.float32),
    }


def _make_delta(seed, scale=0.01, d_out=16, d_in=32):
    g = torch.Generator().manual_seed(seed)
    return {
        26: torch.randn((d_out, d_in), generator=g) * scale,
        27: torch.randn((d_out, d_in), generator=g) * scale,
    }


def test_value_gate_distinguishes_novel_vs_redundant():
    dw = _make_delta(1, scale=0.003)
    # Empty Q_G -> zero overlap -> high V_k -> pass
    g_cold = full_stm.overlap_and_value(dw, q_g={}, eta_norm=0.015, s_qual=1.0, tau_gate=0.40)
    assert g_cold["passed"] and g_cold["overlap_k"] == 0.0 and g_cold["v_k"] > 0.7
    # Span of dw itself -> overlap = 1.0 -> tiny norm score -> blocked
    q_full = {}
    for k, m in dw.items():
        _, _, vh = torch.linalg.svd(m, full_matrices=False)
        q_full[k] = vh.T.contiguous()
    dw_tiny = {k: m * 0.01 for k, m in dw.items()}
    g_red = full_stm.overlap_and_value(dw_tiny, q_g=q_full, eta_norm=0.015, s_qual=1.0)
    assert not g_red["passed"] and g_red["overlap_k"] > 0.99


def test_capa_overlap_cap_does_not_shrink_nullspace():
    w_g_para = torch.tensor([[3.0, 0.0], [0.0, 0.0]])
    dw_opp = torch.tensor([[-1.0, 2.0], [0.0, 0.0]])
    out = full_stm.capa_overlap_merge_capped(w_g_para, dw_opp, step_scale=0.5, max_para_norm=2.5)
    # Reverse component on dim 0 must be removed before adding, and norm capped at 2.5.
    assert out.norm().item() == pytest.approx(2.5, rel=1e-5)
    assert out[0, 1].item() > 0.0


def test_full_stm_server_drift_sub_capa_and_h128_eviction():
    zero = _zero_state()
    srv = full_stm.FullSTMServer("asyncstm", zero, h_buf=4, r_hist=8)
    for step in range(6):
        dw = _make_delta(10 + step, scale=0.02)
        pkt, s_sub = full_stm.pack_with_basis(dw, seed=step, rank=8, r_sub=4)
        base = 0 if step == 5 else max(0, step - 1)
        ev = dict(
            packet_id=f"A1-{step}",
            agent=1,
            base=base,
            finish_ms=100 + step,
            train=dict(gate=dict(v_k=0.75), s_sub=s_sub),
        )
        diag = srv.commit(1, ev, pkt, 100 + step)
        if step == 5:
            # base=0 while version=5 > h_buf=4 -> drift subtraction skipped cleanly.
            assert diag["tau_exceeded_buffer"] is True
        elif step >= 2:
            assert diag["drift_removed"] is True
    assert len(srv.history_diffs) == 4
    v, h, st = srv.read(1)
    assert v == 6 and len(h) == 64
    q_g = srv.read_q_g(1)
    # Check approximate column orthonormality of Q_G
    for k in (26, 27):
        gram = q_g[k].T @ q_g[k]
        assert torch.allclose(gram, torch.eye(gram.shape[0]), atol=1e-4)
        assert torch.isfinite(st[k]).all()


def test_live_realistic_offline_causality_and_no_future_reads():
    games = [
        dict(
            idx=i,
            game=f"g{i}",
            task=("Pick", "Clean", "Heat", "Cool", "Look", "Pick2")[i % 6],
            num_steps=10 + (i % 8),
            prefill_full=8000,
            prefill_kv=2000,
            decode_tokens=60,
            ttt_est_ms=500.0,
        )
        for i in range(60)
    ]
    cfg = SimConfig(
        seed=0, k_agents=10, disconnect_frac=0.3, disconnect_window_s=(30.0, 60.0),
        disconnect_repeat_gap_s=(40.0, 60.0),
    )
    tier_list, queues, meta = live_realistic.partition_live_games(games, cfg, DEFAULT_TIERS)
    srv = full_stm.FullSTMServer("asyncstm", _zero_state())

    def worker(job, state, q_g):
        dw = _make_delta(hash(job.game) % 1000, scale=0.01)
        pkt, s_sub = full_stm.pack_with_basis(dw, seed=job.seq, rank=8, r_sub=4)
        gate = full_stm.overlap_and_value(dw, q_g=q_g, eta_norm=0.015, s_qual=1.0)
        info = dict(success=True, train=dict(gate=gate, s_sub=s_sub))
        return info, (pkt if gate["passed"] else None), 8000 + (job.seq % 5) * 1000

    cuts_seen = []
    eps, cms, cuts, txs, smeta = live_realistic.simulate_live_realistic(
        tier_list, queues, cfg, meta["budget_ms"], srv, worker, lambda c, st: cuts_seen.append(c)
    )
    assert len(eps) == 60
    assert {c["percent"] for c in cuts} == {0, 20, 40, 60, 80, 100, "end"}
    # Offline jobs never pull downlink bytes.
    assert all(e["download_ms"] == 0 for e in eps if e["was_offline"])
    # Strict monotonic commit times & no future commits.
    cm_times = [c["commit_ms"] for c in cms]
    assert cm_times == sorted(cm_times)
    for c in cms:
        assert c["commit_ms"] >= c["finish_ms"]
        assert c["tau_commit"] >= 0
    # Strict non-overlap within each agent's compute lane.
    by_a = {}
    for e in eps:
        by_a.setdefault(e["agent"], []).append(e)
    for a, arr in by_a.items():
        arr.sort(key=lambda x: x["seq"])
        for x, y in zip(arr, arr[1:]):
            assert x["finish_ms"] <= y["launch_ms"]


def test_eval_script_blocks_valid_unseen():
    import sys

    sys.path.insert(0, "scripts")
    import realsim_gpu_eval as ev

    panel = Path("outputs/dec19/ids.csv")
    if panel.exists():
        with pytest.raises(ValueError, match="valid_unseen LOCK"):
            ev.load_panel(panel, panel, None)
