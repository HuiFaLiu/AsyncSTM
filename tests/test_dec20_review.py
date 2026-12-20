from pathlib import Path

import pytest


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import dec20_review
    return dec20_review


def test_window_boundaries_and_empty_cells(review):
    events = [dict(agent=1, task="A", success=True, valid=True, accepted=True,
                   finish_ms=i, commit_ms=i, tau_commit=0, packet_id=str(i)) for i in (5, 6)]
    commits = [dict(members=[dict(packet_id=str(i))], step_norm=i) for i in (5, 6)]
    ends = [(100, 5), ("after_B", 6)]
    cells = list(review.windows(events, commits, ends, ["A", "B"]))
    assert [c["completed"] for c in cells] == [1, 0, 1, 0]
    assert [c["norm_sum"] for c in cells] == [5, 0, 6, 0]
    assert cells[1]["tau_median"] is None
    events[0]["commit_ms"] = 6
    with pytest.raises(ValueError, match="immediate"):
        list(review.windows(events, commits, ends, ["A"]))


def test_action_change_can_leave_success_unchanged(review):
    row = dict(game="a", task="Look", split="valid_seen")
    old = dict(row, initial="scene", steps=[dict(prefix=[1], generated=[3, 4], raw="go a")],
               prefill_tokens=1, decode_tokens=1, success=False)
    new = dict(old, steps=[dict(prefix=[1], generated=[3, 5], raw="go b")])
    review.check_trace(row, old)
    result = review.comparison(row, old, new)
    assert (result["first_step"], result["token_position"], result["delta"]) == (1, 2, 0)
    with pytest.raises(ValueError, match="accounting"):
        review.check_trace(row, dict(new, decode_tokens=2))
    with pytest.raises(ValueError, match="split"):
        review.check_trace(row, dict(new, split="train"))


def test_aggregate_bias_and_episode_error_differ(review):
    result = review.timing("sample", [100, 400], [200, 300])
    assert result["bias_pct"] == 0
    assert result["median_abs_ms"] == 100
    with pytest.raises(ValueError, match="timing"):
        review.timing("empty", [], [])
