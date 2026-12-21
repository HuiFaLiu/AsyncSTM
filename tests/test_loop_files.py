"""Dry-run the script boundary with real tiny Qwen layers and deterministic fake games."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from async_stm.client import action_stm as stm
from async_stm.sim import schedule, store


def fake_episode(model, tok, row, seed):
    step = dict(prefix=[2, 3], generated=[7, 0], raw="7", action_ids=[7],
                stop="eos", legal=True, accepted=True)
    return dict(row, success=True, steps=[step], prefill_tokens=2, decode_tokens=1,
                reason="won", wall_s=1, prefill_ms=1., decode_ms=1.)


def tiny_clock(root):
    folder = root/"clock"
    folder.mkdir()
    train = [dict(split="train", game=str(i), task="Pick", sha256="x") for i in range(4)]
    profiles = [dict(agent=a, prefill_tps=1000, decode_tps=1000, tier="fast",
                     update_factor=1) for a in (1, 2)]
    table = [dict(agent=i%2+1, seq=i//2+1, game=str(i), task="Pick",
                  start_ms=i//2*10, finish_ms=(i//2+1)*10, tie_key=3-i)
             for i in range(4)]
    hashes = {}
    for key, value in dict(train_ids=train, profiles=profiles, schedule=table).items():
        f = folder/f"{key}.csv"
        schedule.dump_csv(f, value)
        hashes[key] = schedule.digest(f)
    store.dump(folder/"manifest.json",dict(seed=0,input_hashes=hashes, budget_ms=20,
                                            cut_ms=[4,8,12,16,20]))
    return SimpleNamespace(root=root,plan=folder)


@pytest.mark.parametrize("spec", ["F-add", "D-add", "D-stale", "F-frozen"])
def test_live_journal(tmp_path, monkeypatch, spec):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import online_loop as loop
    from audit_run import audit
    from frozen_seen import evaluator

    args = tiny_clock(tmp_path)
    monkeypatch.setattr(loop, "shared_manifest", lambda *args:dict(files={}))
    monkeypatch.setattr(loop.constrained, "episode", fake_episode)
    monkeypatch.setattr(loop, "elapsed", lambda start: .5)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    torch.manual_seed(9)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2)).eval()
    tok = SimpleNamespace(decode=lambda ids: str(ids[0]))
    params = list(model.parameters())
    initial = loop.checksum(params)
    heads = stm.install(model)
    clock, method = spec.split("-")
    folder = tmp_path/spec
    loop.run(folder, model, tok, heads, args, method, clock, params, initial)
    report = audit(tmp_path, spec)
    assert report[-1]["version"] == (0 if method=="frozen" else 4)
    assert report[-1]["cut_ms"] == (20 if clock=="F" else 8)
    if spec == "F-add":
        from audit_run import load_run
        from frozen_seen import replay_add
        class Menu:
            @staticmethod
            def decode(prefix, **kw):
                return "hello\nAvailable commands:\n7\nNext command:"
            def __call__(self, choices, **kw):
                assert choices == ["7"]
                return SimpleNamespace(input_ids=[[7]])
        seen = tmp_path/"seen"
        replay_add(tmp_path, model, Menu(), heads, *load_run(tmp_path,spec), seen)
        check = store.read(seen/"external_reads.jsonl")
        assert (check["source"],check["receiver"],check["version"]) == (1,2,2)
        versions = []
        replay_add(tmp_path,model,Menu(),heads,*load_run(tmp_path,spec),seen,
                   lambda h,w: versions.append(h))
        assert len(set(versions)) == 5
    key = report[-1]["state_hash"]
    state = store.load_state(folder/"snapshots", key, "cpu")
    game = dict(split="valid_seen", game="eval", task="Pick", sha256="y")
    ev = evaluator(model,tok,heads,[game],tmp_path/"test",0)
    result = ev(key, state)
    monkeypatch.setattr(loop.constrained, "episode", None)
    assert ev(key, state) == result
    assert loop.checksum(params) == initial
    record = folder/"sealed/A1-1.json"
    entry = store.read(record)
    entry["trace"]["steps"][0]["prefix"].append(0)
    store.dump(record, entry)
    with pytest.raises(ValueError, match="billing"):
        audit(tmp_path, spec)


def test_fork_accounting(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from summarize_seen import paired, relation, weighted_diff
    control = dict(a=True, b=False, c=True)
    treated = dict(a=False, b=True, c=True)
    assert paired(control, treated) == dict(n=3, wins=2, gain=1, loss=1, tie=1, net=0)
    with pytest.raises(ValueError):
        paired(control, dict(a=True))
    p = [dict(task="Pick", change=1), dict(task="Pick", change=0), dict(task="Cool", change=-1)]
    stats = weighted_diff(p, {"Pick":3, "Cool":1})
    assert stats == dict(covered=3,gain=.375,loss=.25,tie=.375,net=.125)
    assert relation(dict(game="pick-Apple-123",task="Pick"),
                    dict(game="pick-Apple-456",task="Pick")) == "same_class_same_object_type"
    with pytest.raises(ValueError):
        weighted_diff(p,{"Look":1})


def test_holdout_estimator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from holdout import estimate, features
    step = dict(prefix=[1,2], generated=[3]*40+[0], action_ids=[3]*40,
                accepted=True,legal=True,stop="eos")
    x = features(dict(steps=[step],success=True))
    assert x == dict(replay_tokens=164, targets=40, blocks=2)
    table = [dict(x,update_ms=1200)]
    assert estimate(table,x) == (1200.,False)
    assert estimate(table,dict(x,targets=50))[1]
    assert estimate(table,dict(x,targets=0)) == (0.,False)


def test_project_excludes_trajectory_and_outcomes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from compile_reference import project
    row = dict(game="example",task="Pick",split="train")
    record = fake_episode(None,None,row,0)
    record["steps"][0].update(prefill_tokens=2,decode_tokens=1)
    path = tmp_path/"0000.json"
    store.dump(path,record)
    profiles = [dict(tier="test",update_factor=2)]
    table = [dict(replay_tokens=4,targets=1,blocks=1,update_ms=18)]
    trace, counts = project([row],tmp_path,table,profiles)
    assert trace == [dict(game="example",task="Pick",prefill_tokens=2,decode_tokens=1,
                          update_ms_test=36)]
    assert counts == dict(estimated_updates=1,outside_range=0)
    store.dump(path,dict(record, success=False))
    assert project([row],tmp_path,table,profiles)[0][0]["update_ms_test"] == 0
    store.dump(path,dict(record, split="valid_unseen"))
    with pytest.raises(ValueError):
        project([row],tmp_path,table,profiles)


def test_trajectory_diagnostic(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from online_diagnostics import first_divergence
    step = dict(prefix=[2],generated=[5,0],feedback="same")
    record = dict(initial="hello",steps=[step,step],success=False)
    assert first_divergence(record, record) is None
    changed = dict(record,steps=[step,dict(step,generated=[4,0])])
    assert first_divergence(record, changed) == 2
    with pytest.raises(ValueError,match="environment drift"):
        first_divergence(record, dict(record,steps=[dict(step,feedback="different")]))


def test_refit_uses_frozen_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from compile_reference import refit_rates
    events = [dict(method="frozen",base=0,valid=False,prefill_ms=100,decode_ms=500,
                   prefill_tokens=800,decode_tokens=15)]
    profiles = [dict(tier="fast"),dict(tier="slow")]
    rates = refit_rates(profiles,events)
    assert rates[0]["decode_tps"] == 30 and rates[1]["prefill_tps"] == 2000
    with pytest.raises(ValueError):
        refit_rates(profiles,[dict(events[0],method="add")])


def test_explicit_rates_and_calibration_csv(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from compile_reference import explicit_rates, load_calibration_csv

    profiles = [dict(tier="fast"), dict(tier="mid"), dict(tier="slow")]
    rates = explicit_rates(profiles, 7736.0, 24.0, label="cal01_zero_branch_12")
    assert [r["decode_tps"] for r in rates] == [24.0, 12.0, 6.0]
    assert rates[0]["origin"] == "cal01_zero_branch_12"
    assert rates[1]["origin"] == "assumed_from_cal01_zero_branch_12"
    with pytest.raises(ValueError):
        explicit_rates(profiles, -1.0, 24.0)

    csv_path = tmp_path/"cal.csv"
    schedule.dump_csv(csv_path, [
        dict(game="g1", replay_tokens=10, targets=2, blocks=1, update_ms=5.5),
    ])
    assert len(load_calibration_csv(csv_path)) == 1
    bad_path = tmp_path/"bad.csv"
    schedule.dump_csv(bad_path, [
        dict(game="g1", replay_tokens=10, targets=2, blocks=1, update_ms=5.5),
        dict(game="g1", replay_tokens=12, targets=3, blocks=1, update_ms=6.5),
    ])
    with pytest.raises(ValueError, match="duplicate"):
        load_calibration_csv(bad_path)
