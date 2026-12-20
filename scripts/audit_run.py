"""Independently check causal joins, billing and communication on a completed run."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from async_stm.sim.schedule import cost_ms, digest, dump_csv, read_csv
from async_stm.sim.store import dump, read


def require(ok, what):
    if not ok:
        raise ValueError(what)


def load_run(root, spec):
    folder = root/spec
    info = read(folder/"complete.json")
    for path, sha in info["hashes"].items():
        require(digest(folder/path) == sha, "corrupt file: "+path)
    manifest = read(folder/"run_manifest.json")
    require(info["base_after"] == manifest["base_hash"], "base model")
    for path, sha in manifest["files"].items():
        require(digest(path) == sha, "input fingerprint changed: "+path)
    events, commits = [[json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
                       for name in ("episodes", "commits")]
    cuts = [read(path) for path in (folder/"cuts").glob("*.json")]
    cuts.sort(key=lambda c:(c["agent"], c["percent"] == "end", c["cut_ms"]))
    return events, commits, cuts


def audit(root, spec):
    clock, method = spec.split("-")
    folder = root/spec
    events, commits, cuts = load_run(root, spec)
    plan = {r["game"]:r for r in read_csv(root/"clock/schedule.csv")}
    profiles = {int(r["agent"]):r for r in read_csv(root/"clock/profiles.csv")}
    meta = read(root/"clock/manifest.json")
    require(method != "local", "audit expects shared state")
    require(len(events) == len(plan) and {e["game"] for e in events} == set(plan), "coverage")
    require([c["cut_ms"] for c in cuts] == [0]+meta["cut_ms"]+[events[-1]["finish_ms"]], "cuts")
    require([c["percent"] for c in cuts] == [0, 20, 40, 60, 80, 100, "end"], "cut tags")
    by_id = {e["packet_id"]:e for e in events if e["valid"]}
    require(len(by_id) == sum(e["valid"] for e in events), "duplicate packet")
    require(len(commits) == cuts[-1]["version"], "terminal version")
    chain = [cuts[0]["state_hash"]]
    written = Counter()
    for i, c in enumerate(commits):
        require((c["before"], c["after"], c["before_hash"]) == (i, i+1, chain[-1]), "commit")
        require(c["commit_ms"] >= (commits[i-1]["commit_ms"] if i else 0), "commit order")
        for m in c["members"]:
            e = by_id[m["packet_id"]]
            written[e["packet_id"]] += 1
            require(all(e[k] == v for k,v in m.items()) and e["accepted"], "membership")
            require(e["finish_ms"] <= e["commit_ms"] == c["commit_ms"] and
                    e["tau_commit"] == i-e["base"] >= 0, "commit time/version")
        chain.append(c["state_hash"])
    require(written == Counter(by_id.keys()), "repeat or missing acceptance")
    ordered = sorted(events, key=lambda e:(e["finish_ms"], e["tie_key"]))
    require(ordered == events, "arrival order")
    prev, counts = Counter(), Counter()
    arrived = 0
    for e in events:
        r = plan[e["game"]]
        a, t, end = e["agent"], e["start_ms"], e["finish_ms"]
        counts[a] += 1
        require(a == int(r["agent"]) and e["seq"] == int(r["seq"]) == counts[a] and
                e["tie_key"] == int(r["tie_key"]) and e["task"] == r["task"], "assignment")
        if method != "sync":
            require(t == prev[a], "unexplained wait")
        prev[a] = end
        u = (e["train"]["train_ms"]+e["train"]["pack_ms"])*float(profiles[a]["update_factor"])
        require(math.isclose(u, e["update_ms"]), "update cost")
        dynamic = cost_ms(e["prefill_tokens"], e["decode_tokens"], u, profiles[a])
        duration = dynamic if clock == "D" else int(r["finish_ms"])-int(r["start_ms"])
        require(dynamic == e["dynamic_cost_ms"] and duration == end-t, "duration")
        visible = sum(c["commit_ms"] <= t for c in commits)
        require(visible == e["base"] and e["state_hash"] == chain[visible], "future read")
        if method not in ("sync", "buffer"):
            require(e["arrival_version"] == arrived, "arrival version")
            if e["valid"]:
                require(e["tau_arr"] == arrived-visible and e["version_after"] == arrived+1
                        and e["commit_ms"] == end, "immediate commit")
                arrived += 1
        stem = folder/"sealed"/f'A{a}-{e["seq"]}'
        entry = read(stem.with_suffix(".json"))
        require(all(e[k] == v for k,v in {**entry["job"], **entry["metrics"]}.items()), "journal")
        trace = entry["trace"]
        require(trace["game"] == e["game"] and trace["split"] == "train"
                and trace["success"] == e["success"], "trace identity")
        steps = trace["steps"]
        require(e["prefill_tokens"] == sum(len(s["prefix"]) for s in steps)
                and e["raw_tokens"] == sum(len(s["generated"]) for s in steps)
                and e["decode_tokens"] == e["raw_tokens"]-len(steps), "billing")
        if e["valid"]:
            require(e["success"] and entry["payload"] == digest(stem.with_suffix(".pt"))
                    and e["train"]["targets"] == sum(len(s["action_ids"]) for s in steps),
                    "payload")
        else:
            require(not entry["payload"] and not e["accepted"], "empty event")
    report = []
    for cut in cuts:
        ms = cut["cut_ms"]
        completed = [e for e in events if e["finish_ms"] <= ms]
        v = sum(c["commit_ms"] <= ms for c in commits)
        require(v == cut["version"] and chain[v] == cut["state_hash"] and
                cut["commit_ms"] == (commits[v-1]["commit_ms"] if v else 0), "snapshot leakage")
        require(len(completed) == cut["completed"] and
                sum(e["success"] for e in completed) == cut["successes"] and
                sum(e["start_ms"] < ms < e["finish_ms"] for e in events) == cut["inflight"],
                "boundary counts")
        require((folder/"snapshots"/(chain[v]+".pt")).exists(), "missing snapshot")
        report.append(dict(**cut, accepted=sum(e["accepted"] and e["commit_ms"] <= ms for e in completed),
                           **{k:sum(e[k] for e in completed)
                              for k in ("prefill_tokens", "decode_tokens", "update_ms")},
                           tasks=dict(Counter(e["task"] for e in completed)),
                           wins=dict(Counter(e["task"] for e in completed if e["success"])),
                           agents=dict(Counter(e["agent"] for e in completed))))
    dump(folder/"audit.json", report)
    agents = []
    for a in profiles:
        subset = [e for e in events if e["agent"] == a]
        agents.append(dict(agent=a, tier=profiles[a]["tier"], tasks=len(subset),
                           successes=sum(e["success"] for e in subset),
                           packets=sum(e["valid"] for e in subset),
                           accepted=sum(e["accepted"] for e in subset),
                           last_ms=prev[a], completed_at_B=sum(e["finish_ms"] <= meta["budget_ms"]
                                                             for e in subset)))
    dump_csv(folder/"agents.csv", agents)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    args = p.parse_args()
    for spec in args.runs:
        print(spec, [(c["percent"], c["version"], c["completed"], c["successes"])
                     for c in audit(args.root, spec)])
