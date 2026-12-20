"""Read-only development evaluations, paired Add forks, and actual external reads."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from audit_run import audit, load_run, require
from online_loop import shared_manifest
from probe import checksum

from async_stm.benchmarks.alfworld import constrained, online
from async_stm.client import action_stm as stm
from async_stm.sim import schedule, server, store


def dev_panel(root):
    rows = schedule.read_csv(root/"clock/eval_ids.csv")
    if (len({r["game"] for r in rows}) != len(rows) or
            any(r["split"] != "valid_seen" for r in rows) or
            Counter(r["task"] for r in rows) != Counter({t:2 for t in online.NAMES})):
        raise ValueError("expected the fixed 12 valid_seen games")
    return rows


def journal(root, e):
    return root/"F-add"/"sealed"/f'A{e["agent"]}-{e["seq"]}'


@torch.no_grad()
def replay_add(root, model, tok, heads, events, commits, cuts, output, evaluate=None):
    """Read every raw packet once per replay. Compare only the last writer for a new pull."""
    zero = store.load_state(root/"F-add/snapshots", cuts[0]["state_hash"], model.device)
    s = server.Server("add", zero)
    by_id = {e["packet_id"]:e for e in events if e["valid"]}
    evidence = []
    if evaluate:
        evaluate(cuts[0]["state_hash"], zero)
    for c in commits:
        m, = c["members"]
        src = by_id[m["packet_id"]]
        path = journal(root, src).with_suffix(".pt")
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
            step = store.read(journal(root, dst).with_suffix(".json"))["trace"]["steps"][0]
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
            evidence.append(dict(source=src["agent"], packet=src["packet_id"],
                                 source_game=src["game"], commit_ms=c["commit_ms"],
                                 receiver=dst["agent"], receiver_seq=dst["seq"], version=version,
                                 start_ms=dst["start_ms"], receiver_game=dst["game"], state_hash=h,
                                 prefix_sha256=online.digest(x.cpu().numpy().tobytes()),
                                 first_token=first, first_changed=first != ids[old[ids].argmax().item()],
                                 first_logit_delta=(new[first]-old[first]).item(),
                                 legal_max_delta=(new[ids]-old[ids]).abs().max().item(),
                                 logit_max=(new-old).abs().max().item()))
    if not evaluate:
        store.lines(output/"external_reads.jsonl", evidence)
        print("external reads", len(evidence), "nonzero legal logits",
              sum(r["legal_max_delta"] > 0 for r in evidence), flush=True)


def online_prompt_commands(tok, prefix):
    text = tok.decode(prefix, clean_up_tokenization_spaces=False)
    return text.rsplit("\nAvailable commands:\n", 1)[1].split("\nNext command:", 1)[0].splitlines()


def evaluator(model, tok, heads, rows, output, seed):
    @torch.inference_mode()
    def evaluate(key, state):
        if server.fingerprint(state) != key:
            raise ValueError("invalid state")
        stm.pull(heads, state)
        results = []
        for i, row in enumerate(rows):
            path = output/"cache"/key/f"{i:02}.json"
            if path.exists():
                result = store.read(path)
                require(result["state_hash"] == key and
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
        store.lines(output/"scores"/(key+".jsonl"), results)
        return results
    return evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--forks", action="store_true")
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    root, output = args.root, args.root/"seen"
    specs = list(dict.fromkeys(args.runs + (["F-add"] if args.external or args.forks else [])))
    if not specs:
        parser.error("choose at least one run")
    for spec in specs:
        audit(root, spec)
    seed = store.read(root/"clock/manifest.json")["seed"]
    common = shared_manifest(root/"clock", seed)
    model, tok = online.load_model()
    base = list(model.parameters())
    before = checksum(base)
    for spec in specs:
        manifest = store.read(root/spec/"run_manifest.json")
        require(manifest["base_hash"] == before and
                all(manifest[k] == v for k,v in common.items()), "model or config mismatch")
    store.verify(output/"run_manifest.json", dict(common, base_hash=before,
                 evaluation=schedule.digest(__file__), panel=schedule.digest(root/"clock/eval_ids.csv")))
    heads = stm.install(model)
    evaluate = evaluator(model, tok, heads, dev_panel(root), output, seed)
    if args.external:
        replay_add(root, model, tok, heads, *load_run(root, "F-add"), output)
    for spec in args.runs:
        _, _, cuts = load_run(root, spec)
        rows = []
        for cut in cuts:
            key = cut["state_hash"]
            state = store.load_state(root/spec/"snapshots", key, model.device)
            results = evaluate(key, state)
            rows.extend(dict(r, method=spec, percent=cut["percent"], version=cut["version"],
                             cut_ms=cut["cut_ms"]) for r in results)
            print(spec, cut["percent"], cut["version"], sum(r["success"] for r in results))
            del state
        store.lines(output/(spec+".jsonl"), rows)
    if args.forks:
        replay_add(root, model, tok, heads, *load_run(root, "F-add"), output, evaluate)
    stm.pull(heads)
    require(checksum(base) == before, "base mutated")
    tag = "-".join(specs)+("-forks" if args.forks else "")+("-reads" if args.external else "")
    store.dump(output/(tag+".verified.json"), dict(base=before, runs=specs, forks=args.forks,
                                                  external=args.external))


if __name__ == "__main__":
    main()
