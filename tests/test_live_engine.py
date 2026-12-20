import math

import pytest
import torch

from async_stm.sim.engine import simulate
from async_stm.sim.schedule import compile_plan, cost_ms, get_costs
from async_stm.sim.server import Server, fingerprint, history_step


def schedule(times=((1, 1, 2), (3, 2))):
    rows = []
    for a, lengths in enumerate(times, 1):
        start = 0
        for i, ms in enumerate(lengths, 1):
            rows.append(dict(agent=a, seq=i, task="Pick", game=f"{a}-{i}",
                             start_ms=start, finish_ms=start+ms, tie_key=len(rows)))
            start += ms
    return rows


def packet(value=1):
    return {0: (torch.tensor([[value]], dtype=torch.float16), torch.ones(1, 1).half())}


def run(method="add", clock="F", missing=(), rows=None):
    server = Server(method, {0: torch.zeros(1, 1)})
    observed, saved = [], []

    def work(job, weights):
        assert job.state_hash == fingerprint(weights)
        observed.append((weights, job.state_hash))
        ok = job.game not in missing
        p = packet() if ok and method != "frozen" else None
        return dict(success=ok), p, 4 if job.agent == 1 else 1

    def capture(cut, weights):
        saved.append(weights[0].item())
        assert fingerprint(weights) == cut["state_hash"]

    events, commits, cuts = simulate(rows or schedule(), clock, method, server, work, capture)
    assert all(fingerprint(w) == h for w, h in observed)
    return events, commits, cuts, saved


def test_protocol_three():
    events, _, cuts, values = run()
    assert [e["base"] for e in events] == [0, 1, 0, 2, 3]
    assert [e["tau_commit"] for e in events] == [0, 0, 2, 1, 1]
    assert [e["version"] for e in cuts] == [0, 1, 2, 3, 4, 5, 5]
    assert values == [0, .5, 1, 1.5, 2, 2.5, 2.5]
    events, _, cuts, _ = run(missing=["1-1"])
    assert events[2]["tau_commit"] == 1
    assert not events[0]["accepted"] and events[0]["tau_arr"] is None
    assert cuts[-1]["version"] == 4
    assert run("frozen")[1] == []


def test_dynamic_and_budget():
    events, _, cuts, _ = run(clock="D")
    assert [e["finish_ms"] for e in events] == [1, 2, 4, 8, 12]
    assert [e["base"] for e in events] == [0, 1, 0, 3, 4]
    assert cuts[-2]["completed"] == 3 and cuts[-2]["inflight"] == 1
    assert cuts[-1]["completed"] == 5 and cuts[-1]["cut_ms"] == 12
    _, _, cuts, _ = run(clock="D", rows=schedule(((10,), (4,))))
    assert cuts[-2]["cut_ms"] == 10 and cuts[-2]["version"] == 2


def test_barriers_and_buffer():
    events, commits, cuts, _ = run("buffer")
    assert [c["version"] for c in cuts] == [0, 0, 0, 1, 1, 2, 2]
    assert [c["packet_count"] for c in commits] == [3, 2]
    assert events[3]["commit_ms"] == 5
    assert events[3]["base"] == 0 and events[3]["tau_commit"] == 1
    events, commits, cuts, _ = run("sync")
    assert [c["commit_ms"] for c in commits] == [3, 5, 7]
    assert [e["base"] for e in events] == [0, 0, 1, 1, 2]
    assert cuts[-2]["version"] == 2
    assert len(run("sync", missing=["1-1", "2-1"])[1]) == 2
    assert len(run("buffer", missing=["1-1", "1-2", "1-3", "2-1", "2-2"])[1]) == 0


def test_tie_snapshot_then_pull():
    rows = schedule(((2, 3), (2, 1)))
    rows[0]["tie_key"] = 10
    events, _, cuts, _ = run(rows=rows)
    assert [e["agent"] for e in events] == [2, 1, 2, 1]
    assert [e["base"] for e in events] == [0, 0, 2, 2]
    assert cuts[2]["version"] == 2 and cuts[2]["inflight"] == 0
    rows[1]["tie_key"] = 10
    with pytest.raises(ValueError):
        run(rows=rows)


def test_system_controls():
    assert run("stale")[3][3] == pytest.approx(1+.5/1.2)
    assert run("fedasync")[3][3] == pytest.approx(1.)
    events, _, _, values = run("local")
    assert values[-2:] == [1.5, 1.]
    assert all(e["base"] == e["seq"]-1 for e in events)
    for mode in ("direction", "matched"):
        _, c, _, values = run(mode)
        assert c[0]["cold"] and not c[1]["cold"]
        assert values[1] == .5
        assert values[3] == pytest.approx(run("stale")[3][3])


def test_history_covariance():
    torch.manual_seed(5)
    hist = None
    expected = torch.zeros(8, 8)
    for _ in range(3):
        a, b = torch.randn(5, 2).half(), torch.randn(2, 8).half()
        hist = q, s = history_step(hist, (a, b))
        d = a.float() @ b.float()
        expected = expected*.97 + d.T @ d
        torch.testing.assert_close((q*s.square()) @ q.T, expected, atol=1e-4, rtol=2e-5)


def test_invalid_packet_does_not_advance():
    server = Server("add", {0: torch.zeros(1, 1)})
    ev = dict(packet_id="1", finish_ms=1, base=0, agent=1)
    for v in (0, math.inf, math.nan):
        with pytest.raises(ValueError):
            server.commit(0, [(ev, packet(v), None)], 1)
    assert server.read(0)[0] == 0
    server.commit(0, [(ev, packet(), None)], 1)
    with pytest.raises(ValueError):
        server.commit(0, [(ev, packet(), None)], 1)
    assert server.read(0)[0] == 1


def test_real_clock_validation():
    p = dict(prefill_tps=4000, decode_tps=135, tier="fast")
    assert cost_ms(4000, 135, 1500, p) == 3500
    with pytest.raises(ValueError):
        cost_ms(0, 0, 0, p)
    with pytest.raises(ValueError):
        cost_ms(1, 1, math.nan, p)
    rows = [dict(game=str(i), task=str(i%3), prefill_tokens=4000, decode_tokens=135,
                 update_ms_fast=1500) for i in range(30)]
    profiles = [p, dict(p, decode_tps=10)]
    plan, meta = compile_plan(*get_costs(rows, rows, profiles))
    events, _, cuts, _ = run(rows=plan)
    assert cuts[-1]["cut_ms"] == meta["budget_ms"]
    assert [e["game"] for e in events] == [r["game"] for r in plan]
    with pytest.raises(ValueError):
        get_costs(rows, rows[:-1], profiles)


@pytest.mark.parametrize("mode", ["add", "stale", "sync", "buffer", "local", "fedasync", "direction"])
def test_restart_after_interruption(tmp_path, mode):
    from async_stm.sim.store import Journal, load_state, save_tensors
    expected = run(mode, "D")[:3]
    computed = []
    def compute(job, weights):
        if len(computed) == 3 and crash:
            raise InterruptedError()
        computed.append(job.game)
        return dict(success=True), packet(), 4 if job.agent == 1 else 1, []

    def capture(cut, weights):
        h = cut["state_hash"]
        save_tensors(tmp_path/(h+".pt"), weights)
        assert torch.equal(load_state(tmp_path, h, "cpu")[0], weights[0])

    def replay():
        worker = Journal(tmp_path/"sealed", compute)
        server = Server(mode, {0: torch.zeros(1, 1)})
        out = simulate(schedule(), "D", mode, server, worker, capture)
        assert worker.replayed == 3
        return out
    crash = True
    with pytest.raises(InterruptedError):
        replay()
    crash = False
    assert replay() == expected
    assert len(set(computed)) == len(computed) == 5


def test_direction_uses_prior_basis_and_matches_step_norm():
    def commit_twice(mode):
        server = Server(mode,{0:torch.zeros(1,2)})
        for i,vec in enumerate(([1.,0.],[1.,1.])):
            ev = dict(packet_id=str(i),finish_ms=i+1,base=0,agent=i+1)
            pkg = {0:(torch.ones(1,1).half(),torch.tensor([vec]).half())}
            previous = server.read(0)[2][0]
            diag = server.commit(0,[(ev,pkg,None)],i+1)
        step = server.read(0)[2][0]-previous
        return step,diag

    direction, diag = commit_twice("direction")
    matched, other = commit_twice("matched")
    decay = 1/1.1
    torch.testing.assert_close(direction,torch.tensor([[.5*decay,.5*decay**.3]]))
    assert diag["coverage"] == pytest.approx(.5)
    assert other["coverage"] == pytest.approx(.5)
    assert diag["history_rank"][0] == 2
    assert matched[0,0].item() == pytest.approx(matched[0,1].item())
    torch.testing.assert_close(direction.norm(),matched.norm())
    assert not torch.allclose(direction,matched)
