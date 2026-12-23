"""Frozen independent valid_seen panel evaluation for live_k10_500 snapshots.

Hard-locks valid_unseen: refuses any split other than valid_seen.
Caches results by (state_hash, seed, game) so shared zero-state (frozen / 0%) runs only once.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from probe import checksum

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm as stm
from async_stm.sim import server, store


def load_panel(panel_csv, ids_csv, exclude_csv):
    ids_map = {}
    with open(ids_csv, newline="") as f:
        for r in csv.DictReader(f):
            ids_map[r["game"]] = r
    excluded = set()
    if exclude_csv and Path(exclude_csv).exists():
        with open(exclude_csv, newline="") as f:
            for r in csv.DictReader(f):
                excluded.add(r["game"])
    rows = []
    with open(panel_csv, newline="") as f:
        for r in csv.DictReader(f):
            g = r["game"]
            if g not in ids_map:
                raise ValueError(f"unknown game in panel: {g}")
            meta = ids_map[g]
            if meta["split"] != "valid_seen":
                raise ValueError(f"valid_unseen LOCK: forbidden split {meta['split']} for {g}")
            if g in excluded:
                raise ValueError(f"panel overlaps excluded set: {g}")
            rows.append(meta)
    return rows


def eval_state(model, tok, heads, state_hash, state_cpu, panel, seed, cache_dir):
    cache_file = cache_dir / f"{state_hash}.json"
    if cache_file.exists():
        data = store.read(cache_file)
        if data["n"] == len(panel) and data["state_hash"] == state_hash:
            return data
    state_gpu = {k: w.to(model.device, torch.float32) for k, w in state_cpu.items()}
    stm.pull(heads, state_gpu)
    results = []
    t0 = time.perf_counter()
    for row in panel:
        torch.manual_seed(online.seed_for(seed, row["game"], "eval"))
        with torch.inference_mode():
            rec = constrained.episode(model, tok, row, seed)
        results.append(dict(
            game=row["game"],
            task=row["task"],
            success=bool(rec["success"]),
            steps=len(rec["steps"]),
            reason=rec["reason"],
        ))
    by_task = {}
    for t in sorted({r["task"] for r in results}):
        sub = [r for r in results if r["task"] == t]
        by_task[t] = dict(wins=sum(r["success"] for r in sub), n=len(sub))
    out = dict(
        state_hash=state_hash,
        seed=seed,
        n=len(results),
        wins=sum(r["success"] for r in results),
        tsr=round(sum(r["success"] for r in results) / len(results), 4),
        by_task=by_task,
        elapsed_s=round(time.perf_counter() - t0, 1),
        episodes=results,
    )
    store.dump(cache_file, out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/dec23/live_k10_500"))
    p.add_argument("--panel", type=Path, default=Path("logs/dev01/panels/dev_seen_48.csv"))
    p.add_argument("--ids", type=Path, default=Path("outputs/dec19/ids.csv"))
    p.add_argument("--exclude", type=Path, default=Path("outputs/dec20/clock/eval_ids.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/dec23/live_k10_500/seen48"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shared-cuts", nargs="+", default=["0", "40", "80", "100", "end"])
    p.add_argument("--local-agents", nargs="+", type=int, default=[1, 2, 5, 6, 9, 10])
    p.add_argument("methods", nargs="+")
    args = p.parse_args()

    panel = load_panel(args.panel, args.ids, args.exclude)
    cache_dir = args.out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model, tok = online.load_model()
    base_params = list(model.parameters())
    initial = checksum(base_params)
    heads = stm.install(model)
    online.generate(model, tok.encode("Hello"), {tok.eos_token_id})

    summary = {}
    for method in args.methods:
        folder = args.root / method
        if not (folder / "complete.json").exists():
            print("SKIP incomplete", folder, flush=True)
            continue
        m_res = {}
        if method == "local":
            for ag in args.local_agents:
                cut_path = folder / "cuts" / f"{ag}-end.json"
                if not cut_path.exists():
                    continue
                cut = store.read(cut_path)
                st = store.load_state(folder / "snapshots", cut["state_hash"], "cpu")
                ev = eval_state(
                    model, tok, heads, cut["state_hash"], st, panel, args.seed, cache_dir
                )
                m_res[f"A{ag}-end"] = {k: v for k, v in ev.items() if k != "episodes"}
                print(f"{method} A{ag}-end: {ev['wins']}/{ev['n']} ({ev['tsr']*100:.1f}%)",
                      flush=True)
        else:
            cuts_to_eval = ["0"] if method == "frozen" else args.shared_cuts
            for pct in cuts_to_eval:
                cut_path = folder / "cuts" / f"0-{pct}.json"
                if not cut_path.exists():
                    continue
                cut = store.read(cut_path)
                st = store.load_state(folder / "snapshots", cut["state_hash"], "cpu")
                if server.fingerprint(st) != cut["state_hash"]:
                    raise ValueError("snapshot hash mismatch")
                ev = eval_state(
                    model, tok, heads, cut["state_hash"], st, panel, args.seed, cache_dir
                )
                m_res[str(pct)] = {k: v for k, v in ev.items() if k != "episodes"}
                print(
                    f"{method} cut={pct}: {ev['wins']}/{ev['n']} ({ev['tsr']*100:.1f}%) "
                    f"v={cut['version']}",
                    flush=True,
                )
        summary[method] = m_res

    stm.pull(heads)
    if checksum(base_params) != initial:
        raise RuntimeError("base model changed during eval")
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print("EVAL COMPLETE ->", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
