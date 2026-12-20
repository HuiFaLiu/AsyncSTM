"""Unit and integration tests for DEV-01 tooling (Local-only, panels, cache, supervision)."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from async_stm.benchmarks.alfworld.online import NAMES
from async_stm.client import action_stm as stm
from async_stm.sim import panels, schedule, store


def _tiny_model(seed=11):
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            attn_implementation="eager",
        )
    ).eval()


def test_trie_allowed_and_prefix_collision():
    # "go to cabinet 1" = [5,6,7], "go to cabinet 10" = [5,6,7,8], "11" = [5,6,7,9]
    options = [[5, 6, 7], [5, 6, 7, 8], [5, 6, 7, 9], [10, 11]]
    eos = 0
    allowed = stm.trie_allowed(options, [5, 6, 7, 9], eos)
    assert allowed == [[5, 10], [6], [7], [0, 8, 9]]
    # Exact prefix action sees j=0 as branch inside action_ids; EOS choice occurs after.
    allowed_short = stm.trie_allowed(options, [5, 6, 7], eos)
    assert allowed_short == [[5, 10], [6], [7]]
    with pytest.raises(ValueError, match="not in admissible trie"):
        stm.trie_allowed(options, [5, 6, 12], eos)


def test_three_supervision_modes_decomposition_and_forced_skip():
    model = _tiny_model(7)
    heads = stm.install(model)
    # Token 0 is branch ([7, 8, 9]), token 1 is forced ([11]), token 2 is branch ([12, 13]).
    step = dict(
        prefix=[1, 2, 3],
        action_ids=[7, 11, 12],
        generated=[7, 11, 12, 0],
        accepted=True,
        legal=True,
        stop="eos",
        allowed_tokens=[[7, 8, 9], [11], [12, 13]],
    )
    record = dict(success=True, steps=[step])
    assert stm.chunks(record, supervision="full_vocab") == [[(0, 0), (0, 1), (0, 2)]]
    assert stm.chunks(record, supervision="branch_full_vocab") == [[(0, 0), (0, 2)]]
    assert stm.chunks(record, supervision="branch_admissible") == [[(0, 0), (0, 2)]]

    # Exact identity: full_vocab_CE(j) == admissible_CE(j) - log P(allowed_j)
    ids = step["prefix"] + step["action_ids"]
    x = torch.tensor([ids])
    with torch.no_grad():
        h = model.model(x[:, :-1], use_cache=False).last_hidden_state
        logits = model.lm_head(h[0, [2, 4]]).float()
        mass_loss = -(
            logits[0].softmax(0)[[7, 8, 9]].sum().log()
            + logits[1].softmax(0)[[12, 13]].sum().log()
        )
    full_branch = stm.action_loss(model, step, [0, 2], supervision="branch_full_vocab")
    adm_branch = stm.action_loss(
        model, step, [0, 2], supervision="branch_admissible", allowed_by_pos=step["allowed_tokens"]
    )
    torch.testing.assert_close(full_branch, adm_branch + mass_loss, atol=1e-5, rtol=1e-5)

    # All three modes run cleanly and reduce their respective loss on the source step.
    deltas = {}
    for mode in stm.SUPERVISION_MODES:
        delta, stats = stm.update(model, heads, record, supervision=mode)
        assert delta is not None
        assert stats["supervision"] == mode
        assert stats["total_action_tokens"] == 3
        assert stats["targets"] == (3 if mode == "full_vocab" else 2)
        assert stats["loss"][1] < stats["loss"][0]
        deltas[mode] = delta
    # Branch_full_vocab vs branch_admissible produce distinct updates because mass_loss != 0.
    assert not torch.allclose(deltas["branch_full_vocab"][1], deltas["branch_admissible"][1])

    # A step with ONLY forced tokens yields empty mask in branch modes, non-empty in full_vocab.
    forced_step = dict(step, allowed_tokens=[[7], [11], [12]])
    forced_rec = dict(success=True, steps=[forced_step])
    assert stm.update(model, heads, forced_rec, supervision="full_vocab")[0] is not None
    for mode in ("branch_full_vocab", "branch_admissible"):
        d, st = stm.update(model, heads, forced_rec, supervision=mode)
        assert d is None and st["reason"] == "empty_mask"


def test_panel_builder_and_unseen_lock(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from dev_panels import create_panel

    ids_rows = []
    idx = 0
    for split, per_task in (("train", 3), ("valid_seen", 5), ("valid_unseen", 2)):
        for task in NAMES:
            for k in range(per_task):
                ids_rows.append(
                    dict(split=split, game=f"{split}/{task}-{k}", task=task, sha256=f"h{idx:04d}")
                )
                idx += 1
    ids_path = tmp_path / "ids.csv"
    schedule.dump_csv(ids_path, ids_rows)

    used_12 = [
        r for r in ids_rows if r["split"] == "valid_seen" and r["game"].endswith(("-0", "-1"))
    ]
    used_path = tmp_path / "used12.csv"
    schedule.dump_csv(used_path, used_12)

    out_csv = tmp_path / "indep12.csv"
    panel, meta = create_panel(ids_path, out_csv, exclude_paths=[used_path], per_class=2, seed=100)
    assert len(panel) == 12 and meta["count"] == 12
    assert {r["game"] for r in panel}.isdisjoint({r["game"] for r in used_12})
    assert all(r["split"] == "valid_seen" for r in panel)

    # All remaining (per_class=0) should yield 5-2=3 per class -> 18 games.
    panel_all = panels.build_dev_panel(ids_rows, exclude_rows=used_12, per_class=0, seed=100)
    assert len(panel_all) == 18

    # Unseen lock must refuse valid_unseen by default.
    unseen_rows = [r for r in ids_rows if r["split"] == "valid_unseen"]
    with pytest.raises(ValueError, match="valid_unseen is locked"):
        panels.validate_panel(unseen_rows, ids_rows=ids_rows)
    assert len(
        panels.validate_panel(unseen_rows, ids_rows=ids_rows, allowed_splits=("valid_unseen",))
    ) == len(unseen_rows)

    # Overlap with excluded games must fail.
    with pytest.raises(ValueError, match="overlaps excluded"):
        panels.validate_panel(used_12, ids_rows=ids_rows, exclude_games={used_12[0]["game"]})


def _make_decoupled_plan(plan_dir):
    plan_dir.mkdir(parents=True)
    train = [
        dict(split="train", game=f"Pick-Apple-{i}", task="Pick", sha256=f"t{i}") for i in range(4)
    ]
    profiles = [
        dict(agent=a, prefill_tps=1000, decode_tps=1000, tier="fast", update_factor=1)
        for a in (1, 2)
    ]
    table = [
        dict(
            agent=i % 2 + 1,
            seq=i // 2 + 1,
            game=f"Pick-Apple-{i}",
            task="Pick",
            start_ms=(i // 2) * 10,
            finish_ms=(i // 2 + 1) * 10,
            tie_key=3 - i,
        )
        for i in range(4)
    ]
    hashes = {}
    for key, value in dict(train_ids=train, profiles=profiles, schedule=table).items():
        f = plan_dir / f"{key}.csv"
        schedule.dump_csv(f, value)
        hashes[key] = schedule.digest(f)
    store.dump(
        plan_dir / "manifest.json",
        dict(seed=0, input_hashes=hashes, budget_ms=20, cut_ms=[4, 8, 12, 16, 20]),
    )


def test_local_only_audit_cache_isolation_and_sharing_attribution(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import online_loop as loop
    from audit_run import audit, load_run
    from frozen_seen import evaluator, panel_fingerprint
    from summarize_seen import compare_shared_vs_local, curve

    plan_dir = tmp_path / "plans" / "seed0"
    run_root = tmp_path / "runs"
    _make_decoupled_plan(plan_dir)

    def fake_train_episode(model, tok, row, seed):
        step = dict(
            prefix=[2, 3],
            generated=[7, 0],
            raw="7",
            action_ids=[7],
            stop="eos",
            legal=True,
            accepted=True,
            allowed_tokens=[[7, 8]],
        )
        return dict(
            row,
            success=True,
            steps=[step],
            prefill_tokens=2,
            decode_tokens=1,
            reason="won",
            wall_s=1.0,
            prefill_ms=1.0,
            decode_ms=1.0,
        )

    monkeypatch.setattr(
        loop,
        "shared_manifest",
        lambda plan, seed, supervision="full_vocab": dict(files={}, supervision=supervision),
    )
    monkeypatch.setattr(loop.constrained, "episode", fake_train_episode)
    monkeypatch.setattr(loop, "elapsed", lambda start: 0.5)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    model = _tiny_model(13)
    tok = SimpleNamespace(decode=lambda ids: str(ids[0]))
    params = list(model.parameters())
    initial = loop.checksum(params)
    heads = stm.install(model)

    args = SimpleNamespace(root=run_root, plan=plan_dir, supervision="branch_admissible")
    for spec in ("F-add", "F-local", "D-local"):
        clock, method = spec.split("-")
        loop.run(run_root / spec, model, tok, heads, args, method, clock, params, initial)

    # Audit both shared and per-agent local runs with decoupled --plan!
    add_report = audit(run_root, "F-add", plan=plan_dir)
    flocal_report = audit(run_root, "F-local", plan=plan_dir)
    dlocal_report = audit(run_root, "D-local", plan=plan_dir)
    assert len(add_report) == 7 and add_report[-1]["version"] == 4
    assert len(flocal_report) == 14  # 2 agents x 7 cuts
    assert len(dlocal_report) == 14
    assert sorted({c["agent"] for c in flocal_report}) == [1, 2]
    assert all(c["version"] == 2 for c in flocal_report if c["percent"] == "end")

    # Tampering a local commit to cross-agent must fail audit!
    commits_path = run_root / "D-local" / "commits.jsonl"
    orig_commits = commits_path.read_text()
    tampered = orig_commits.replace('"agent": 1', '"agent": 2', 1)
    commits_path.write_text(tampered)
    with pytest.raises(ValueError):
        audit(run_root, "D-local", plan=plan_dir)
    commits_path.write_text(orig_commits)

    # Test cache isolation across two distinct panels & two seeds on the SAME output dir!
    panel_a = [
        dict(split="valid_seen", game="Pick-Mug-1", task="Pick", sha256="p1"),
        dict(split="valid_seen", game="Look-Lamp-1", task="Look", sha256="p2"),
    ]
    panel_b = [
        dict(split="valid_seen", game="Pick-Mug-1", task="Pick", sha256="p1"),
        dict(split="valid_seen", game="Clean-Bowl-1", task="Clean", sha256="p3"),
    ]
    eval_calls = []

    def fake_eval_episode(model, tok, row, seed):
        eval_calls.append((row["game"], seed, round(heads[1].pulled.norm().item(), 6)))
        # Shared Add has 4 commits vs Local's 2; Pick-Mug-1 wins for any nonzero norm.
        norm_val = stm.norm([m.pulled for m in heads.values()])
        won = (row["game"] == "Pick-Mug-1" and norm_val > 0) or (
            row["game"] == "Look-Lamp-1" and norm_val > 1e-6 and seed == 0
        )
        return dict(
            row,
            success=bool(won),
            steps=[],
            prefill_tokens=2,
            decode_tokens=1,
            reason="won" if won else "limit",
            wall_s=0.1,
        )

    monkeypatch.setattr(loop.constrained, "episode", fake_eval_episode)
    seen_dir = run_root / "seen_indep"
    ev_a_s0 = evaluator(model, tok, heads, panel_a, seen_dir, seed=0)
    ev_b_s0 = evaluator(model, tok, heads, panel_b, seen_dir, seed=0)
    ev_a_s1 = evaluator(model, tok, heads, panel_a, seen_dir, seed=1)

    for spec in ("F-add", "F-local"):
        _, _, cuts = load_run(run_root, spec)
        for c in cuts:
            st = store.load_state(run_root / spec / "snapshots", c["state_hash"], "cpu")
            ev_a_s0(c["state_hash"], st)

    # Zero state on panel_b reuses Pick-Mug-1 cache from panel_a and runs only Clean-Bowl-1.
    zero_hash = add_report[0]["state_hash"]
    zero_state = store.load_state(run_root / "F-add/snapshots", zero_hash, "cpu")
    calls_before = len(eval_calls)
    ev_b_s0(zero_hash, zero_state)
    assert len(eval_calls) == calls_before + 1 and eval_calls[-1][0] == "Clean-Bowl-1"
    # Seed 1 does NOT collide with Seed 0 cache!
    ev_a_s1(zero_hash, zero_state)
    assert len(eval_calls) == calls_before + 3
    assert panel_fingerprint(panel_a) != panel_fingerprint(panel_b)

    # Summarize Local-only per-agent and compare F-add vs F-local with experience counts!
    panel_csv = tmp_path / "panel_a.csv"
    schedule.dump_csv(panel_csv, panel_a)
    local_rows, local_meta = curve(
        run_root, "F-local", panel=panel_csv, seen=seen_dir, plan=plan_dir
    )
    assert len(local_rows) == 14
    assert sorted(local_meta["by_agent_auc"]) == [1, 2]
    assert len(local_meta["by_cut"]) == 7

    comp_rows, detail = compare_shared_vs_local(
        run_root, "F-add", "F-local", panel=panel_csv, seen=seen_dir, plan=plan_dir
    )
    assert len(comp_rows) == 7 and len(detail) == 14
    end_row = comp_rows[-1]
    assert end_row["percent"] == "end"
    assert end_row["shared_version"] == 4
    assert end_row["local_mean_version"] == 2.0 and end_row["local_max_version"] == 2
    assert (seen_dir / "F-add_vs_F-local.json").exists()
    assert (seen_dir / "F-add_vs_F-local.csv").exists()
