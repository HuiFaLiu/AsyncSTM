"""Fixed-state, paired ALFWorld decoding experiment. No updates or simulation."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm
from async_stm.sim import server, store

ROOT = Path("outputs/dec26_factorial")
SOURCE = Path("outputs/dec25_full3553/asyncstm_v2_full_seed42")
BATCH = 28
ENV_SEED = 42
THINK = 64
CELLS = (("A", 42), ("B", 42), ("C", 42), ("D", 42), ("B", 0), ("D", 0), ("B", 1), ("D", 1))
CUTS = {
    0: "3eba36c1d3b33afd922c3103a89aaaa94415005c869abb3b3d1a957ace0403dd",
    20: "7fcf1d81e3636b4e07408f44370159d103e35337d6d42854be255c43d3adc32b",
}
THINK_RULES = constrained.RULES.replace(
    "Reply with exactly one command copied verbatim from Available commands. No explanation or punctuation.",
    "First write one short Thought (one line, at most 20 words) about progress and the next step. "
    "Then write Action: followed by exactly one command copied verbatim from Available commands.",
)


def name(cut, arm, seed):
    if cut not in CUTS or (arm, seed) not in CELLS:
        raise ValueError("unregistered cell")
    return f"{arm}_p{cut}_s{seed}"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def panel():
    with open("outputs/dec19/ids.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "valid_seen"]
    if len(rows) != 140 or len({r["game"] for r in rows}) != 140:
        raise ValueError("panel mismatch")
    for row in rows:
        path = Path(row["game"])
        root = Path(os.environ["ALFWORLD_DATA"]) / "json_2.1.1/valid_seen"
        if (
            "valid_unseen" in str(path).lower()
            or path.is_absolute()
            or ".." in path.parts
            or root.resolve() not in (root / path).resolve().parents
            or digest(root / path) != row["sha256"]
        ):
            raise ValueError("unsafe or changed game")
    # Interleave tasks for live monitoring. Same batches across all cells.
    rows.sort(key=lambda r: online.seed_for(ENV_SEED, r["game"], "panel"))
    return rows


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def manifest(cut, arm, seed, rows):
    meta = store.read(SOURCE / f"cuts_by_games/0-{cut}.json")
    if meta["state_hash"] != CUTS[cut] or meta["completed"] != (711 if cut else 0):
        raise ValueError("wrong snapshot")
    model_dir = Path(os.environ["QWEN_DIR"])
    files = [
        Path(p)
        for p in (
            "scripts/factorial_seen.py",
            "scripts/factorial_gpu.sh",
            "scripts/server_env.sh",
            "src/async_stm/benchmarks/alfworld/constrained.py",
            "src/async_stm/benchmarks/alfworld/online.py",
            "src/async_stm/client/action_stm.py",
            "src/async_stm/sim/store.py",
            "src/async_stm/sim/server.py",
        )
    ]
    cfg = dict(
        cut=meta,
        arm=arm,
        seed=seed,
        env_seed=ENV_SEED,
        split="valid_seen",
        think_greedy_max=THINK if arm in "CD" else 0,
        temperature=0.4 if arm in "BD" else 0,
        system=THINK_RULES if arm in "CD" else constrained.RULES,
        batch=BATCH,
        max_steps=50,
        context="same whole turns as constrained.prompt (4096), no past thoughts",
        backend="transformers sdpa, bf16 + separate fp32 STM, exact token prefix KV reuse",
        seed_policy=dict(
            global_rng="PYTHONHASHSEED,random,numpy,torch,cuda=seed",
            derive="online.seed_for(s, game, purpose) = int(sha256(json.dumps([s,game,purpose]))[:8],16)",
            env="(42,game,env)",
            order="(42,game,panel)",
            action="random.Random((seed,game,action:step:depth) derived seed).random(), zero based, sorted IDs, inverse CDF",
        ),
    )
    return dict(
        id=name(cut, arm, seed),
        config=cfg,
        config_sha256=online.digest(json.dumps(cfg, sort_keys=True).encode()),
        panel_sha256=online.digest(json.dumps(rows, sort_keys=True).encode()),
        panel=rows,
        source_sha256={str(p): digest(p) for p in files},
        model_files={
            p.name: digest(p) for p in sorted(model_dir.iterdir()) if p.suffix in (".json", ".txt")
        },
        model_hash=store.read(SOURCE / "run_manifest.json")["base_hash"],
        git_commit=command("git", "rev-parse", "HEAD"),
        branch=command("git", "branch", "--show-current"),
        git_status=command("git", "status", "--porcelain"),
        argv=sys.argv,
        python=sys.version,
        packages={
            p: importlib.metadata.version(p)
            for p in ("torch", "transformers", "numpy", "textworld", "tokenizers")
        },
        gpu=command(
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ),
        cuda=torch.version.cuda,
        env={
            k: os.environ[k]
            for k in (
                "PYTHONHASHSEED",
                "CUBLAS_WORKSPACE_CONFIG",
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
            )
        },
    )


def prepare(tok, history, menu, think):
    ids, dropped = constrained.prompt(tok, history, menu)
    if not think:
        return ids, dropped
    kept = [history[0]] + history[1 + dropped :]
    tail = "\nGoal: " + history[0].split("Your task is to:")[-1].strip()
    tail += "\nAvailable commands:\n" + "\n".join(menu) + "\nNext command:"
    prefix = tok.apply_chat_template(
        [
            {"role": "system", "content": THINK_RULES},
            {"role": "user", "content": "\n".join(kept) + tail},
        ],
        add_generation_prompt=True,
        tokenize=True,
    )
    return prefix + tok.encode("Thought:", add_special_tokens=False), dropped


def trie(tok, menu):
    tree = {}
    for word, ids in zip(menu, tok(menu, add_special_tokens=False).input_ids):
        if not ids or len(ids) >= 64 or tok.decode(ids) != word or tok.eos_token_id in ids:
            raise ValueError("unexpected legal command")
        node = tree
        for token in ids:
            node = node.setdefault(token, {})
        node[tok.eos_token_id] = {}
    if not tree:
        raise ValueError("empty menu")
    return tree


def choose(scores, allowed, uniform=None):
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite action logits")
    if uniform is None:
        return allowed[scores.argmax().item()]
    cdf = (scores.double() / 0.4).softmax(0).cumsum(0)
    return allowed[min(len(allowed) - 1, int((cdf <= uniform).sum()))]


def shared(a, b):
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return j
    return min(len(a), len(b))


class PrefixBatch:
    """Reuse only an exact causal prefix of each game's preceding prompt.

    KV slots from other games, suffixes (menus, thoughts, actions) and padding
    are never visible. Position IDs count real tokens, including across gaps.
    """

    def __init__(self, model):
        self.model = model
        self.cache = DynamicCache()
        self.mask = torch.zeros((0, 0), dtype=torch.long, device=model.device)
        self.prev = {}

    def prefill(self, keys, prompts):
        old = [self.prev.get(k, (i, [])) for i, k in enumerate(keys)]
        lengths = [min(len(p) - 1, shared(p, r)) for p, (_, r) in zip(prompts, old)]
        width = max(lengths)
        device = self.model.device
        if width:
            # Pack valid cached positions in original token order, then mask unused slots.
            indices = torch.tensor([i for i, _ in old], device=device)
            source = self.mask.index_select(0, indices)
            cols = torch.arange(source.size(1), device=device)
            picks = torch.where(source.bool(), cols, source.size(1)).sort(dim=1).values[:, :width]
            picks = picks.clamp_max(source.size(1) - 1)
            cache = DynamicCache()
            for layer, (k, v) in enumerate(self.cache):

                def select(t):
                    # [B, heads, tokens, dim] -> same, with the selected rows and tokens
                    return t.transpose(1, 2)[indices[:, None], picks].transpose(1, 2).contiguous()

                cache.update(select(k), select(v), layer)
            self.cache = cache
            self.mask = (
                cols[:width][None, :].lt(torch.tensor(lengths, device=device)[:, None]).long()
            )
        else:
            self.cache = DynamicCache()
            self.mask = torch.zeros((len(keys), 0), dtype=torch.long, device=device)
        self.prev = {k: (i, p) for i, (k, p) in enumerate(zip(keys, prompts))}
        return self.advance([p[n:] for p, n in zip(prompts, lengths)]), lengths

    def advance(self, seqs):
        width = max(map(len, seqs))
        x = torch.tensor([[0] * (width - len(s)) + s for s in seqs], device=self.model.device)
        valid = torch.arange(width, device=x.device)[None, :] >= (
            width - torch.tensor(list(map(len, seqs)), device=x.device)[:, None]
        )
        positions = self.mask.sum(1, keepdim=True) + valid.long().cumsum(1) - 1
        for start in range(0, width, 256):
            sl = slice(start, start + 256)
            self.mask = torch.cat([self.mask, valid[:, sl].long()], dim=1)
            result = self.model(
                x[:, sl],
                attention_mask=self.mask,
                position_ids=positions[:, sl].clamp_min(0),
                use_cache=True,
                past_key_values=self.cache,
                logits_to_keep=1,
            )
            self.cache = result.past_key_values
        return result.logits[:, -1]


def decode(engine, tok, keys, prompts, menus, think, sample, seed, step):
    logits, reused = engine.prefill(keys, prompts)
    thoughts = [[] for _ in keys]
    stop = ["off"] * len(keys)
    if think:
        stop = ["cap"] * len(keys)
        active = set(range(len(keys)))
        for _ in range(THINK):
            tokens = logits.argmax(-1).tolist()
            feed = [[] for _ in keys]
            for i in list(active):
                token = tokens[i]
                if token in (tok.eos_token_id, tok.pad_token_id):
                    stop[i] = "eos"
                    active.remove(i)
                else:
                    thoughts[i].append(token)
                    feed[i] = [token]
                    if "\n" in tok.decode([token]):
                        stop[i] = "newline"
                        active.remove(i)
            if any(feed):
                logits = engine.advance(feed)
            if not active:
                break
        logits = engine.advance([tok.encode("\nAction:", add_special_tokens=False)] * len(keys))
    nodes = [trie(tok, m) for m in menus]
    gen = [[] for _ in keys]
    for depth in range(64):
        options = [sorted(n) for n in nodes]
        # Transfer only legal logits where there is an actual choice.
        pairs = [(i, t) for i, a in enumerate(options) if len(a) > 1 for t in a]
        if pairs:
            rows, cols = zip(*pairs)
            scores = logits[list(rows), list(cols)].float().cpu()
        offset = 0
        feed = []
        for i, a in enumerate(options):
            if not a:
                feed.append([])
                continue
            token = a[0]
            if len(a) > 1:
                u = None
                if sample:
                    u = random.Random(
                        online.seed_for(seed, keys[i], f"action:{step}:{depth}")
                    ).random()
                token = choose(scores[offset : offset + len(a)], a, u)
                offset += len(a)
            gen[i].append(token)
            nodes[i] = nodes[i][token]
            feed.append([token] if nodes[i] else [])
        if not any(nodes):
            break
        logits = engine.advance(feed)
    results = []
    for i, g in enumerate(gen):
        word = tok.decode(g[:-1])
        if g[-1] != tok.eos_token_id or word not in menus[i]:
            raise ValueError("trie decoding error")
        results.append(
            dict(
                action=word,
                action_tokens=len(g) - 1,
                think_tokens=len(thoughts[i]),
                think_chars=len(tok.decode(thoughts[i])),
                think_stop=stop[i],
                prefix_tokens=len(prompts[i]),
                reused=reused[i],
                menu=menus[i],
            )
        )
    return results


def metrics(trace):
    return dict(
        steps=len(trace),
        repeat_ratio=1 - len({s["action"] for s in trace}) / len(trace),
        mean_think_chars=sum(s["think_chars"] for s in trace) / len(trace),
        think_tokens=sum(s["think_tokens"] for s in trace),
        action_tokens=sum(s["action_tokens"] for s in trace),
        prefill_tokens=sum(s["prefix_tokens"] - s["reused"] for s in trace),
    )


def audit_record(record, row, ident):
    trace = record["trace"]
    if (
        record["id"] != ident
        or row["split"] != "valid_seen"
        or any(row[k] != record[k] for k in row)
        or not 1 <= len(trace) <= 50
        or record["reason"] != ("won" if record["success"] else "limit")
        or (not record["success"] and len(trace) != 50)
        or any(record[k] != v for k, v in metrics(trace).items())
    ):
        raise ValueError("episode metadata mismatch")
    for s in trace:
        if (
            s["action"] not in s["menu"]
            or not 0 <= s["reused"] < s["prefix_tokens"]
            or not 0 <= s["think_tokens"] <= THINK
            or (s["think_stop"] == "off") != (ident[0] in "AB")
            or (ident[0] in "AB" and s["think_tokens"])
        ):
            raise ValueError("illegal step")


def evaluate_batch(model, tok, indexed, arm, seed, ident):
    engine = PrefixBatch(model)
    envs = {}
    records = {}
    observations = {}
    histories = {}
    try:
        for idx, row in indexed:
            if row["split"] != "valid_seen":
                raise ValueError("split locked")
            envs[idx] = online.environment(row, ENV_SEED)
            obs = envs[idx].reset()
            observations[idx] = obs
            histories[idx] = [obs.feedback]
            records[idx] = dict(**row, id=ident, initial=obs.feedback, trace=[])
        for step in range(50):
            active = list(observations)
            keys = [records[i]["game"] for i in active]
            menus = [sorted(observations[i].admissible_commands) for i in active]
            prompts, drops = zip(
                *(prepare(tok, histories[i], m, arm in "CD") for i, m in zip(active, menus))
            )
            results = decode(
                engine, tok, keys, prompts, menus, arm in "CD", arm in "BD", seed, step
            )
            for i, s, dropped in zip(active, results, drops):
                obs, _, done = envs[i].step(s["action"])
                histories[i].append(f"> {s['action']}\n{obs.feedback}")
                rec = records[i]
                rec["trace"].append(dict(**s, dropped=dropped, feedback=obs.feedback))
                if done or step == 49:
                    del observations[i]
                    rec.update(
                        success=bool(obs.won),
                        reason="won" if obs.won else ("done" if done and step < 49 else "limit"),
                        **metrics(rec["trace"]),
                    )
                else:
                    observations[i] = obs
            if step % 10 == 0 or not observations:
                print(
                    f"[batch {indexed[0][0]:04}] step={step+1} active={len(observations)} "
                    f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
                )
            if not observations:
                break
        return records
    finally:
        for env in envs.values():
            env.close()


def summarize(records):
    wins = [r for r in records if r["success"]]
    fails = [r for r in records if not r["success"]]

    def stats(rs):
        w = sum(r["success"] for r in rs)
        return dict(n=len(rs), wins=w, tsr=w / len(rs))

    def mean(rs, key):
        return sum(r[key] for r in rs) / len(rs) if rs else None

    return dict(
        **stats(records),
        by_task={
            t: stats([r for r in records if r["task"] == t])
            for t in sorted(set(r["task"] for r in records))
        },
        win_avg_steps=mean(wins, "steps"),
        fail_avg_steps=mean(fails, "steps"),
        fail_repeat_ratio_mean=mean(fails, "repeat_ratio"),
        think_tokens=mean(records, "think_tokens"),
        action_tokens=mean(records, "action_tokens"),
        prefill_tokens=mean(records, "prefill_tokens"),
        mean_think_chars=mean(records, "mean_think_chars"),
        thought_stops=dict(Counter(s["think_stop"] for r in records for s in r["trace"])),
        total_format_err=0,
        total_inadmissible_err=0,
    )


def checksum(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


@torch.inference_mode()
def main(cut, arm, seed):
    ident = name(cut, arm, seed)
    out = ROOT / ident
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise ValueError("set PYTHONHASHSEED before launch")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = panel()
    spec = manifest(cut, arm, seed, rows)
    path = out / "run_manifest.json"
    # Preserve original launch provenance. Documentation-only commits can follow launch.
    if path.exists():
        saved = store.read(path)
        for key in ("git_commit", "git_status", "branch"):
            spec[key] = saved[key]
    store.verify(path, spec)
    print(f"[loading] {ident} {spec['config_sha256']} {spec['gpu']}")
    model, tok = online.load_model()
    base = list(model.parameters())
    before = checksum(base)
    if before != spec["model_hash"]:
        raise ValueError("wrong base model")
    heads = action_stm.install(model)
    snap = spec["config"]["cut"]
    state = store.load_state(SOURCE / snap["snapshot_dir"], CUTS[cut], "cpu")
    action_stm.pull(heads, state)
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("trainable weights")
    records = []
    total = 0
    for start in range(0, len(rows), BATCH):
        indexed = list(enumerate(rows[start : start + BATCH], start))
        marker = out / "batches" / f"{start:04}.json"
        if not marker.exists():
            tick = time.monotonic()
            batch = evaluate_batch(model, tok, indexed, arm, seed, ident)
            for i, row in indexed:
                audit_record(batch[i], row, ident)
                store.dump(out / "episodes" / f"{i:04}.json", batch[i])
            store.dump(
                marker,
                dict(
                    seconds=time.monotonic() - tick,
                    sha256={
                        f"{i:04}": digest(out / "episodes" / f"{i:04}.json") for i, _ in indexed
                    },
                ),
            )
        batch_log = store.read(marker)
        total += batch_log["seconds"]
        for i, row in indexed:
            ep = out / "episodes" / f"{i:04}.json"
            if digest(ep) != batch_log["sha256"][f"{i:04}"]:
                raise ValueError("changed episode")
            r = store.read(ep)
            audit_record(r, row, ident)
            records.append(r)
        n = len(records)
        w = sum(r["success"] for r in records)
        print(
            f"[react-eval] {n}/140 wins={w}/{n} ({100*w/n:.2f}%) el={total:.0f}s eta={total*(140-n)/n:.0f}s"
        )
    after = checksum(base)
    fingerprint = server.fingerprint({k: m.pulled for k, m in heads.items()})
    if (
        after != before
        or fingerprint != CUTS[cut]
        or len(list((out / "episodes").glob("*.json"))) != len(rows)
    ):
        raise ValueError("final audit failed")
    result = dict(
        id=ident,
        split="valid_seen",
        base_hash_ok=True,
        base_hash_before=before,
        base_hash_after=after,
        state_hash=fingerprint,
        elapsed_s=total,
        **summarize(records),
    )
    store.dump(
        out / "audit.json",
        dict(
            passed=True,
            manifest=digest(path),
            state=fingerprint,
            n=len(records),
            batches={p.name: digest(p) for p in sorted((out / "batches").glob("*.json"))},
        ),
    )
    store.dump(out / "summary.json", result)
    print("[audited]", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cut", type=int, choices=CUTS, required=True)
    parser.add_argument("--arm", choices=list("ABCD"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    main(**vars(parser.parse_args()))
