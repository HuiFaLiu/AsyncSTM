"""Unit tests for the full realistic async FL-Agent discrete-event simulator."""
from async_stm.sim.realistic import SimConfig, assign_tiers, simulate_realistic


def _make_games(n=60):
    tasks = ["Pick", "Look", "Clean", "Heat", "Cool", "Pick2"]
    games = []
    for i in range(n):
        t = tasks[i % len(tasks)]
        steps = 28 if t == "Pick2" else 10 + (i % 8)
        games.append(dict(
            idx=i,
            game=f"{t}-obj-{i}/trial/game.tw-pddl",
            task=t,
            success=(i % 2 == 0),
            num_steps=steps,
            prefill_full=steps * 600,
            prefill_kv=steps * 180,
            decode_tokens=steps * 8,
            action_tokens=steps * 6 if (i % 2 == 0) else 0,
            replay_tokens=steps * 1200 if (i % 2 == 0) else 0,
        ))
    return games


def test_tier_ratio_assignment():
    assert [t.name for t in assign_tiers(5)] == ["tier1", "tier1", "tier2", "tier2", "tier3"]
    assert [t.name for t in assign_tiers(10)].count("tier1") == 4
    assert [t.name for t in assign_tiers(10)].count("tier2") == 4
    assert [t.name for t in assign_tiers(10)].count("tier3") == 2


def test_async_network_delay_and_causality():
    games = _make_games(80)
    res = simulate_realistic(games, SimConfig(seed=0, k_agents=5, include_ttt=False))
    eps, cms = res["episodes"], res["commits"]
    assert len(eps) == 80
    # Every upload strictly takes positive network time (no upload_delay=0).
    assert cms and all(c["commit_ms"] > c["finish_ms"] for c in cms)
    assert all(c["upload_ms"] > 0 for c in cms)
    # Every commit is strictly ordered and tau is consistent with base version.
    assert [c["version"] for c in cms] == list(range(1, len(cms) + 1))
    commit_times = [c["commit_ms"] for c in cms]
    for i in range(1, len(commit_times)):
        assert commit_times[i] >= commit_times[i - 1]
    for e in eps:
        vis = sum(1 for t in commit_times if t <= e["launch_ms"])
        assert e["base"] <= vis
        if e["valid"]:
            assert e["start_ms"] >= e["launch_ms"]
            assert e["finish_ms"] > e["start_ms"]
    assert res["summary"]["t1_over_tk"] > 0.70


def test_offline_buffering_and_reconnection_burst():
    games = _make_games(180)
    res = simulate_realistic(
        games,
        SimConfig(
            seed=1, k_agents=10, disconnect_frac=0.2,
            disconnect_window_s=(210.0, 420.0),
        ),
    )
    s = res["summary"]
    assert s["offline_windows"]
    assert s["offline_buffered_commits"] >= 1
    # Verify buffered packets waited until after the offline window ended.
    for c in res["commits"]:
        if c["was_offline_buffered"]:
            wins = s["offline_windows"][str(c["agent"])]
            assert any(ws <= c["finish_ms"] < we and c["tx_start_ms"] >= we for ws, we in wins)
    assert s["tau_max"] > 0


def test_sync_barrier_and_kv_toggle():
    games = _make_games(60)
    a_kv = simulate_realistic(games, SimConfig(seed=0, k_agents=5, kv_cache=True))
    a_nokv = simulate_realistic(games, SimConfig(seed=0, k_agents=5, kv_cache=False))
    s_kv = simulate_realistic(games, SimConfig(seed=0, k_agents=5, kv_cache=True, mode="sync"))
    assert a_kv["summary"]["total_wall_ms"] < a_nokv["summary"]["total_wall_ms"]
    assert s_kv["summary"]["total_wall_ms"] > a_kv["summary"]["total_wall_ms"]


def test_worstcase_pick2_binds_slow_tier():
    games = _make_games(90)
    res = simulate_realistic(
        games, SimConfig(seed=0, k_agents=10, allocation="worstcase_pick2"),
    )
    p2_slow = sum(1 for e in res["episodes"] if e["task"] == "Pick2" and e["tier"] == "tier3")
    p2_all = sum(1 for e in res["episodes"] if e["task"] == "Pick2")
    assert p2_slow >= int(0.75 * p2_all)
