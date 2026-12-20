"""Read-only frozen evaluations (shared & Local-only), paired Add forks, and external reads."""
import argparse
import json
from pathlib import Path

import torch
from audit_run import audit, load_run, require
from online_loop import shared_manifest
from probe import checksum

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm as stm
from async_stm.sim import panels, schedule, server, store


def panel_fingerprint(rows):
    payload = [[r["split"], r["game"], r["task"], r["sha256"]] for r in rows]
    return online.digest(json.dumps(payload, separators=(",", ":")).encode())[:12]


def cache_item_key(seed, row):
    payload = [seed, row["split"], row["game"], row["sha256"]]
    return online.digest(json.dumps(payload, separators=(",", ":")).encode())[:16]


def load_panel(panel_path, ids_path=None, exclude_paths=(), allow_unseen=False):
    rows = schedule.read_csv(panel_path)
    ids_rows = schedule.read_csv(ids_path) if ids_path is not None else None
    excluded = {r["game"] for path in exclude_paths for r in schedule.read_csv(path)}
    allowed = ("valid_seen", "valid_unseen") if allow_unseen else ("valid_seen",)
    return panels.validate_panel(
        rows,
        ids_rows=ids_rows,
        allowed_splits=allowed,
        exclude_games=excluded,
    )


def dev_panel(root):
    return load_panel(root/"clock/eval_ids.csv", allow_unseen=False)


def journal(root, e, run_spec="F-add"):
    return root/run_spec/"sealed"/f'A{e["agent"]}-{e["seq"]}'


@torch.no_grad()
def replay_add(root, model, tok, heads, events, commits, cuts, output,
               evaluate=None, run_spec="F-add"):
    """Read every raw packet once per replay. Compare only the last writer for a new pull."""
    zero = store.load_state(root/run_spec/"snapshots", cuts[0]["state_hash"], model.device)
    s = server.Server("add", zero)
    by_id = {e["packet_id"]:e for e in events if e["valid"]}
    evidence = []
    if evaluate:
        evaluate(cuts[0]["state_hash"], zero)
    for c in commits:
        m, = c["members"]
        src = by_id[m["packet_id"]]
        path = journal(root, src, run_spec=run_spec).with_suffix(".pt")
        packet = torch.load(path, map_location="cpu", weights_only=True)
        _, h, before = s.read(0)
        require(h == c["before_hash"], "pre-commit hash mismatch")
        s.commit(0, [(src, packet, None)], c["commit_ms"])
        version, h, after = s.read(0)
        require(h == c["state_hash"] and version == c["after"], "Add replay divergence")
        if evaluate:
            evaluate(h, after)
            continue
        for dst in events:
            if dst["base"] != version or dst["agent"] == src["agent"]:
                continue
            require(dst["start_ms"] >= c["commit_ms"] and dst["state_hash"] == h,
                    "unavailable model")
            dst_path = journal(root, dst, run_spec=run_spec).with_suffix(".json")
            step = store.read(dst_path)["trace"]["steps"][0]
            prefix = step["prefix"]
            choices = online_prompt_commands(tok, prefix)
            # Evaluate the exact observed prefix. No action from this check feeds an agent.
            x = torch.tensor([prefix], device=model.device)
            def logits(state):
                stm.pull(heads, state)
                return model(x, use_cache=True, logits_to_keep=1).logits[0, -1].float()
            old, new = logits(before), logits(after)
            ids = sorted({ids[0] for ids in tok(
                choices, add_special_tokens=False).input_ids})
            first = step["generated"][0]
            require(first == ids[new[ids].argmax().item()], "first-token replay mismatch")
            evidence.append(dict(
                source=src["agent"], packet=src["packet_id"],
                source_game=src["game"], commit_ms=c["commit_ms"],
                receiver=dst["agent"], receiver_seq=dst["seq"], version=version,
                start_ms=dst["start_ms"], receiver_game=dst["game"], state_hash=h,
                prefix_sha256=online.digest(x.cpu().numpy().tobytes()),
                first_token=first,
                first_changed=first != ids[old[ids].argmax().item()],
                first_logit_delta=(new[first]-old[first]).item(),
                legal_max_delta=(new[ids]-old[ids]).abs().max().item(),
                logit_max=(new-old).abs().max().item(),
            ))
    if not evaluate:
        store.lines(output/"external_reads.jsonl", evidence)
        print("external reads", len(evidence), "nonzero legal logits",
              sum(r["legal_max_delta"] > 0 for r in evidence), flush=True)


def online_prompt_commands(tok, prefix):
    return stm.extract_prompt_commands(tok, prefix)


def evaluator(model, tok, heads, rows, output, seed, panel_tag=None):
    panel_id = panel_tag or panel_fingerprint(rows)

    @torch.inference_mode()
    def evaluate(key, state):
        if server.fingerprint(state) != key:
            raise ValueError("invalid state")
        stm.pull(heads, state)
        results = []
        for i, row in enumerate(rows):
            item_key = cache_item_key(seed, row)
            path = output/"cache"/key/f"{item_key}.json"
            if path.exists():
                result = store.read(path)
                require(result["state_hash"] == key and result["seed"] == seed and
                        all(result[k] == v for k, v in row.items()), "cache mismatch")
            else:
                torch.manual_seed(online.seed_for(seed, row["game"], "rollout"))
                result = constrained.episode(model, tok, row, seed)
                result.update(state_hash=key, seed=seed)
                store.dump(path, result)
                print(key[:10], i, row["task"], result["success"], round(result["wall_s"], 2),
                      flush=True)
            results.append({k:result[k] for k in ("state_hash", "seed", "game", "task", "success",
                                                   "reason", "prefill_tokens", "decode_tokens",
                                                   "wall_s")})
        require(server.fingerprint({k:m.pulled for k,m in heads.items()}) == key,
                "evaluation mutated STM")
        require(not any(p.grad is not None or p.requires_grad for p in model.parameters()),
                "evaluation touched gradients")
        store.lines(output/"scores"/panel_id/(key+".jsonl"), results)
        return results
    return evaluate


def _check_run_compatibility(manifest, common, before, plan):
    require(manifest["base_hash"] == before, "base model mismatch")
    for k in ("seed", "model", "data", "dtype", "prompt", "max_steps", "seed_rule"):
        require(manifest.get(k) == common.get(k), f"config mismatch: {k}")
    plan_key = str((plan/"manifest.json").resolve())
    require(manifest.get("files", {}).get(plan_key) == common["files"][plan_key],
            "plan manifest mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--panel", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ids", type=Path, default=None)
    parser.add_argument("--exclude-panel", type=Path, action="append", default=[])
    parser.add_argument("--allow-unseen", action="store_true")
    parser.add_argument("--forks-run", default="F-add")
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--forks", action="store_true")
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    root = args.root
    plan = args.plan if args.plan is not None else root/"clock"
    panel_path = args.panel if args.panel is not None else plan/"eval_ids.csv"
    output = args.out if args.out is not None else root/"seen"
    extra = [args.forks_run] if args.external or args.forks else []
    specs = list(dict.fromkeys(args.runs + extra))
    if not specs:
        parser.error("choose at least one run")
    panel_rows = load_panel(
        panel_path,
        ids_path=args.ids,
        exclude_paths=args.exclude_panel,
        allow_unseen=args.allow_unseen,
    )
    panel_id = panel_fingerprint(panel_rows)
    for spec in specs:
        audit(root, spec, plan=plan)
    seed = store.read(plan/"manifest.json")["seed"]
    common = shared_manifest(plan, seed)
    model, tok = online.load_model()
    base = list(model.parameters())
    before = checksum(base)
    for spec in specs:
        manifest = store.read(root/spec/"run_manifest.json")
        _check_run_compatibility(manifest, common, before, plan)
    store.verify(output/"run_manifest.json", dict(
        common,
        base_hash=before,
        evaluation=schedule.digest(__file__),
        panel=schedule.digest(panel_path),
        panel_id=panel_id,
        panel_count=len(panel_rows),
        allow_unseen=args.allow_unseen,
    ))
    heads = stm.install(model)
    evaluate = evaluator(model, tok, heads, panel_rows, output, seed, panel_tag=panel_id)
    if args.external:
        replay_add(root, model, tok, heads, *load_run(root, args.forks_run), output,
                   run_spec=args.forks_run)
    for spec in args.runs:
        _, _, cuts = load_run(root, spec)
        rows = []
        for cut in cuts:
            key = cut["state_hash"]
            state = store.load_state(root/spec/"snapshots", key, model.device)
            results = evaluate(key, state)
            rows.extend(dict(r, method=spec, agent=cut["agent"], percent=cut["percent"],
                             version=cut["version"], cut_ms=cut["cut_ms"]) for r in results)
            print(spec, f"A{cut['agent']}", cut["percent"], cut["version"],
                  sum(r["success"] for r in results))
            del state
        store.lines(output/(spec+".jsonl"), rows)
    if args.forks:
        replay_add(root, model, tok, heads, *load_run(root, args.forks_run), output, evaluate,
                   run_spec=args.forks_run)
    stm.pull(heads)
    require(checksum(base) == before, "base mutated")
    tag = "-".join(specs)+("-forks" if args.forks else "")+("-reads" if args.external else "")
    store.dump(output/(tag+".verified.json"), dict(base=before, runs=specs, forks=args.forks,
                                                  external=args.external, panel_id=panel_id))


if __name__ == "__main__":
    main()
