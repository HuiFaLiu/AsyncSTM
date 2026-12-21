"""Small-scale real-7B resume smoke test for RUN-01 before launching full 3,553-game runs.

Builds a 5-game train plan (1 short game per agent, including known wins from reference3553),
runs F-add with a forced SIGTERM interruption after 2 sealed episodes, resumes via the exact
same online_loop.py command, verifies replayed >= 2 + audit, runs F-local + audit, evaluates
a 2-game disjoint valid_seen panel via frozen_seen.py, checks summarize_seen --compare-local,
and confirms valid_unseen lock rejects unseen panels.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from async_stm.sim import schedule, store


def pick_smoke_games(ref_dir, full_plan):
    """Pick 6 short train games (4 wins + 2 short episodes) across agents 1..5.

    Agent 2 receives two games so F-add exercises a genuine cross-agent read (base > 0)
    after Agent 1 finishes its earlier short win.
    """
    ref_ids = {r["game"]: i for i, r in enumerate(schedule.read_csv(full_plan / "train_ids.csv"))}
    profiles = {int(r["agent"]): r for r in schedule.read_csv(full_plan / "profiles.csv")}
    train_by_game = {r["game"]: r for r in schedule.read_csv(full_plan / "train_ids.csv")}
    short_wins, short_fails = [], []
    for row in schedule.read_csv(full_plan / "reference.csv"):
        idx = ref_ids[row["game"]]
        r = store.read(ref_dir / f"{idx:04}.json")
        if r["split"] != "train":
            raise ValueError(f"unexpected split: {r['split']}")
        # Use quick Pick/Look episodes so the full smoke test finishes in ~3-5 minutes.
        if r["task"] not in ("Pick", "Look"):
            continue
        item = (r["decode_tokens"], r["prefill_tokens"], idx, r["game"], r["task"], r["success"])
        if r["success"]:
            short_wins.append(item)
        else:
            short_fails.append(item)
    short_wins.sort()
    short_fails.sort()
    chosen = short_wins[:4] + short_fails[:2]
    if len(chosen) < 6:
        raise RuntimeError("not enough short games found for smoke test")
    # Put wins on A2(seq1), A1(seq1), A3(seq1), A2(seq2) so A1-1 finishes first and A2-2 reads v=2.
    assignments = [(2, 1), (1, 1), (3, 1), (2, 2), (5, 1), (4, 1)]
    selected = []
    for (agent, seq), item in zip(assignments, chosen):
        _, _, _, game, task, won = item
        selected.append((agent, seq, train_by_game[game], won))
    return selected, profiles


def build_smoke_plan(full_plan, ref_dir, out_dir):
    plan_dir = out_dir / "clock"
    plan_dir.mkdir(parents=True, exist_ok=True)
    selected, profiles = pick_smoke_games(ref_dir, full_plan)
    ref_map = {r["game"]: r for r in schedule.read_csv(full_plan / "reference.csv")}
    train_rows, sched_rows = [], []
    ends = {}
    for tie, (agent, seq, row, _) in enumerate(sorted(selected, key=lambda x: (x[0], x[1]))):
        prof = profiles[agent]
        ref_row = ref_map[row["game"]]
        dur = schedule.cost_ms(
            int(ref_row["prefill_tokens"]),
            int(ref_row["decode_tokens"]),
            float(ref_row["update_ms_" + prof["tier"]]),
            prof,
        )
        start = ends.get(agent, 0)
        finish = start + dur
        ends[agent] = finish
        train_rows.append(row)
        sched_rows.append(dict(
            agent=agent,
            seq=seq,
            game=row["game"],
            task=row["task"],
            start_ms=start,
            finish_ms=finish,
            tie_key=tie,
        ))
    prof_rows = [profiles[a] for a in sorted(profiles)]
    sched_rows.sort(key=lambda r: (r["finish_ms"], r["tie_key"]))
    for i, r in enumerate(sched_rows):
        r["event"] = i + 1
        r["pull_after_event"] = sum(
            1 for prev in sched_rows[:i] if prev["finish_ms"] <= r["start_ms"]
        )
    budget = max(r["finish_ms"] for r in sched_rows)
    hashes = {}
    for name, values in dict(
        train_ids=train_rows,
        profiles=prof_rows,
        schedule=sched_rows,
    ).items():
        path = plan_dir / f"{name}.csv"
        schedule.dump_csv(path, values)
        hashes[name] = schedule.digest(path)
    meta = dict(
        seed=0,
        mode="run01_resume_smoke",
        source_plan=str(full_plan),
        source_plan_manifest_sha256=schedule.digest(full_plan / "manifest.json"),
        input_hashes=hashes,
        budget_ms=budget,
        cut_ms=[budget * j // 5 for j in range(1, 6)],
    )
    store.dump(plan_dir / "manifest.json", meta)
    return plan_dir, selected


def build_tiny_seen_panel(panel_path, out_dir):
    rows = schedule.read_csv(panel_path)
    if any(r["split"] != "valid_seen" for r in rows):
        raise ValueError("smoke eval panel must contain valid_seen only")
    picked = rows[:2]
    tiny = out_dir / "tiny_seen_2.csv"
    schedule.dump_csv(tiny, picked)
    return tiny


def run_cmd(cmd, env):
    print("CMD:", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def run_interrupted_f_add(plan_dir, out_dir, env, target_sealed=2):
    sealed_dir = out_dir / "F-add" / "sealed"
    cmd = [
        sys.executable, "-u", "scripts/online_loop.py",
        "--plan", str(plan_dir),
        "--root", str(out_dir),
        "--supervision", "full_vocab",
        "F-add",
    ]
    print("CMD (will interrupt after sealed >= %d):" % target_sealed,
          " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, env=env)
    interrupted = False
    try:
        while proc.poll() is None:
            count = len(list(sealed_dir.glob("A*.json"))) if sealed_dir.exists() else 0
            if count >= target_sealed:
                print(f"interrupting F-add after {count} sealed episodes", flush=True)
                proc.send_signal(signal.SIGTERM)
                interrupted = True
                break
            time.sleep(0.5)
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    sealed_after = len(list(sealed_dir.glob("A*.json"))) if sealed_dir.exists() else 0
    if not interrupted or sealed_after < target_sealed or sealed_after >= 6:
        raise RuntimeError(
            f"unexpected interrupt state: interrupted={interrupted}, sealed={sealed_after}"
        )
    if (out_dir / "F-add" / "complete.json").exists():
        raise RuntimeError("F-add finished before interruption")
    print(f"interrupt verified: sealed={sealed_after}, complete.json absent", flush=True)
    return sealed_after


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, default=Path("outputs/dec21/train3553_seed0/clock"))
    p.add_argument("--ref", type=Path, default=Path("outputs/dec20/reference3553"))
    p.add_argument("--out", type=Path, default=Path("outputs/dec21/smoke_run01"))
    p.add_argument("--panel", type=Path, default=Path("logs/dev01/panels/dev_seen_48.csv"))
    p.add_argument("--ids", type=Path, default=Path("outputs/dec19/ids.csv"))
    p.add_argument("--exclude-panel", type=Path, default=Path("outputs/dec20/clock/eval_ids.csv"))
    p.add_argument("--gpu", default="3")
    args = p.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError(f"smoke output dir must be empty or new: {args.out}")
    t0 = time.perf_counter()
    plan_dir, selected = build_smoke_plan(args.plan, args.ref, args.out)
    tiny_panel = build_tiny_seen_panel(args.panel, args.out)
    print("smoke games:", [(a, q, r["task"], won, r["game"]) for a, q, r, won in selected],
          flush=True)

    gpu_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    sealed_before = run_interrupted_f_add(plan_dir, args.out, gpu_env, target_sealed=2)
    # Exact same command resumes from sealed/.
    run_cmd([
        sys.executable, "-u", "scripts/online_loop.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "--supervision", "full_vocab",
        "F-add",
    ], gpu_env)
    comp_add = store.read(args.out / "F-add" / "complete.json")
    if comp_add["replayed"] < sealed_before:
        raise RuntimeError(f"expected replayed >= {sealed_before}, got {comp_add['replayed']}")
    run_cmd([
        sys.executable, "-u", "scripts/audit_run.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "F-add",
    ], cpu_env)

    # Run F-local + audit to verify Local-only pipeline end-to-end.
    run_cmd([
        sys.executable, "-u", "scripts/online_loop.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "--supervision", "full_vocab",
        "F-local",
    ], gpu_env)
    run_cmd([
        sys.executable, "-u", "scripts/audit_run.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "F-local",
    ], cpu_env)

    seen_dir = args.out / "seen2"
    run_cmd([
        sys.executable, "-u", "scripts/frozen_seen.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "--panel", str(tiny_panel),
        "--ids", str(args.ids),
        "--exclude-panel", str(args.exclude_panel),
        "--out", str(seen_dir),
        "F-add", "F-local",
    ], gpu_env)
    run_cmd([
        sys.executable, "-u", "scripts/summarize_seen.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "--panel", str(tiny_panel),
        "--seen", str(seen_dir),
        "--compare-local", "F-add", "F-local",
        "F-add", "F-local",
    ], cpu_env)

    # Confirm valid_unseen lock refuses unseen panels without --allow-unseen.
    unseen_rows = [r for r in schedule.read_csv(args.ids) if r["split"] == "valid_unseen"][:1]
    unseen_csv = args.out / "unseen_lock_probe.csv"
    schedule.dump_csv(unseen_csv, unseen_rows)
    res = subprocess.run([
        sys.executable, "-u", "scripts/frozen_seen.py",
        "--plan", str(plan_dir),
        "--root", str(args.out),
        "--panel", str(unseen_csv),
        "--ids", str(args.ids),
        "--out", str(args.out / "seen_forbidden"),
        "F-add",
    ], env=cpu_env, capture_output=True, text=True)
    if res.returncode == 0:
        raise RuntimeError("valid_unseen lock unexpectedly allowed unseen panel")
    unseen_csv.unlink()

    comp_local = store.read(args.out / "F-local" / "complete.json")
    import json as _json
    add_events = [
        _json.loads(line)
        for line in (args.out / "F-add" / "episodes.jsonl").read_text().splitlines()
    ]
    nonzero_bases = sum(e["base"] > 0 for e in add_events)
    if nonzero_bases == 0:
        raise RuntimeError("smoke F-add did not exercise any non-zero base read")
    summary = dict(
        ok=True,
        elapsed_s=round(time.perf_counter() - t0, 2),
        sealed_before_resume=sealed_before,
        nonzero_bases_f_add=nonzero_bases,
        f_add=comp_add,
        f_local=comp_local,
        unseen_lock_blocked=True,
        compare_exists=(seen_dir / "F-add_vs_F-local.json").exists(),
        base_hash_match=comp_add["base_after"] == comp_local["base_after"],
    )
    store.dump(args.out / "smoke_summary.json", summary)
    print("SMOKE_OK", summary, flush=True)


if __name__ == "__main__":
    main()
