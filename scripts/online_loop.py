"""True TextWorld interaction at launch, immutable packet journal, independent F/D runs."""
import argparse
import importlib.metadata
import os
import sys
import time
from pathlib import Path

import torch
from probe import checksum, elapsed

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm as stm
from async_stm.sim import engine, schedule, server, store


def shared_manifest(plan, seed, supervision="full_vocab"):
    files = [Path(m.__file__) for m in (online, constrained, stm, engine, schedule, server, store)]
    model_path = Path(os.environ["QWEN_DIR"])
    files += [Path(__file__), Path("scripts/probe.py"), online.CONFIG,
              Path("logs/overnight1220/weights.sha256"), plan/"manifest.json",
              *model_path.glob("*.json")]
    return dict(seed=seed, model=str(model_path), data=os.environ["ALFWORLD_DATA"],
                gpu=torch.cuda.get_device_name(), python=sys.version,
                versions={k: importlib.metadata.version(k) for k in
                          ("torch", "transformers", "textworld", "numpy", "accelerate", "scipy")},
                hash_seed=os.environ["PYTHONHASHSEED"],
                cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                files={str(p.resolve()): schedule.digest(p) for p in files},
                dtype="bf16+fp32", prompt="constrained", supervision=supervision,
                max_steps=50, seed_rule="sha256",
                lr=.0015, epochs=2, rank=16, iterations=3, eta=.5, batch_size=1)


def inputs(plan):
    meta = store.read(plan/"manifest.json")
    for name, digest in meta["input_hashes"].items():
        if schedule.digest(plan/(name+".csv")) != digest:
            raise ValueError("plan changed: "+name)
    rows = [{k: v if k in ("game", "task") else int(v) for k, v in row.items()}
            for row in schedule.read_csv(plan/"schedule.csv")]
    games = {r["game"]:r for r in schedule.read_csv(plan/"train_ids.csv")}
    if (any(r["split"] != "train" for r in games.values())
            or {r["game"] for r in rows} != set(games)
            or any(games[r["game"]]["task"] != r["task"] for r in rows)
            or max(r["finish_ms"] for r in rows) != meta["budget_ms"]):
        raise ValueError("invalid training schedule")
    profiles = {int(r["agent"]):r for r in schedule.read_csv(plan/"profiles.csv")}
    return rows, games, profiles, meta["seed"]


def train_packet(model, heads, record, seed, method, supervision="full_vocab", tok=None):
    if method == "frozen" or not stm.chunks(record, supervision=supervision, tok=tok):
        why = "frozen" if method == "frozen" else ("empty_mask" if record["success"] else "failed")
        return None, dict(reason=why, train_ms=0., pack_ms=0., supervision=supervision)
    torch.cuda.synchronize()
    start = time.perf_counter()
    delta, stats = stm.update(model, heads, record, supervision=supervision, tok=tok)
    stats.update(train_ms=elapsed(start), pack_ms=0.)
    if delta is None:
        return None, stats
    start = time.perf_counter()
    packet = stm.pack(delta, online.seed_for(seed, record["game"], "svd"))
    stats.update(pack_ms=elapsed(start))
    stats.update(stm.compression_stats(delta, packet))
    if stats["decoded_norm"] == 0:
        return None, dict(stats, reason="quantized_zero")
    return packet, stats


def run(folder, model, tok, heads, args, method, clock, base_params, initial):
    supervision = getattr(args, "supervision", "full_vocab")
    rows, games, profiles, seed = inputs(args.plan)
    base_manifest = shared_manifest(args.plan, seed, supervision)
    manifest = dict(base_manifest, method=method, clock=clock, base_hash=initial,
                    supervision=supervision)
    store.verify(folder/"run_manifest.json", manifest)
    if (folder/"complete.json").exists():
        print("already complete", folder)
        return
    stm.pull(heads)
    zero = {k: head.pulled.clone() for k, head in heads.items()}
    global_stm = server.Server(method, zero)

    def compute(job, state):
        if server.fingerprint(state) != job.state_hash:
            raise RuntimeError("mutated start weights")
        stm.pull(heads, state)
        if any(not torch.equal(m.pulled, state[k]) for k, m in heads.items()):
            raise RuntimeError("pull failed")
        torch.manual_seed(online.seed_for(seed, job.game, "rollout"))
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            record = constrained.episode(model, tok, games[job.game], seed)
        steps = record["steps"]
        if any(tok.decode(s["action_ids"]) != s["raw"] for s in steps if s["action_ids"]):
            raise ValueError("action round trip failure")
        packet, stats = train_packet(model, heads, record, seed, method,
                                     supervision=supervision, tok=tok)
        if any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise RuntimeError("residual leaked")
        profile = profiles[job.agent]
        u = (stats["train_ms"]+stats["pack_ms"])*float(profile["update_factor"])
        ms = schedule.cost_ms(record["prefill_tokens"], record["decode_tokens"], u, profile)
        metrics = {k:record[k] for k in ("success", "reason", "wall_s", "prefill_tokens",
                                          "decode_tokens", "prefill_ms", "decode_ms")}
        metrics.update(method=method, clock=clock, seed=seed, update_ms=u,
                       train=stats, dynamic_cost_ms=ms, actions=len(steps),
                       raw_tokens=sum(len(s["generated"]) for s in steps),
                       peak_bytes=torch.cuda.max_memory_allocated())
        return metrics, packet, ms, record

    def save(cut, state):
        key = cut["state_hash"]
        path = folder/"snapshots"/(key+".pt")
        if path.exists():
            store.load_state(path.parent, key, "cpu")
        else:
            if server.fingerprint(state) != key:
                raise ValueError("snapshot mismatch")
            store.save_tensors(path, state)
        store.verify(folder/"cuts"/f'{cut["agent"]}-{cut["percent"]}.json', cut)

    worker = store.Journal(folder/"sealed", compute)
    events, commits, cuts = engine.simulate(rows, clock, method, global_stm, worker, save)
    stm.pull(heads)
    after = checksum(base_params)
    if after != initial:
        raise RuntimeError("base model changed")
    store.lines(folder/"episodes.jsonl", events)
    store.lines(folder/"commits.jsonl", commits)
    schedule.dump_csv(folder/"cuts.csv", cuts)
    summary = dict(tasks=len(events), successes=sum(e["success"] for e in events),
                   packets=sum(e["valid"] for e in events), commits=len(commits),
                   replayed=worker.replayed, end_ms=events[-1]["finish_ms"], base_after=after,
                   budget_ms=max(r["finish_ms"] for r in rows),
                   hashes={k:schedule.digest(folder/k) for k in
                           ("episodes.jsonl", "commits.jsonl", "cuts.csv", "run_manifest.json")})
    store.dump(folder/"complete.json", summary)
    print(folder, summary, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, default=Path("outputs/dec20/clock"))
    p.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    p.add_argument("--supervision", choices=stm.SUPERVISION_MODES, default="full_vocab")
    p.add_argument("runs", nargs="+", help="e.g. F-add D-stale F-local")
    args = p.parse_args()
    inputs(args.plan)
    model, tok = online.load_model()
    base_params = list(model.parameters())
    initial = checksum(base_params)
    heads = stm.install(model)
    online.generate(model, tok.encode("Hello"), {tok.eos_token_id})
    for spec in args.runs:
        clock, method = spec.split("-")
        run(args.root/spec, model, tok, heads, args, method, clock, base_params, initial)


if __name__ == "__main__":
    main()
