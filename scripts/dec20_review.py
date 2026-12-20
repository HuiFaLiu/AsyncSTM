"""CPU-only review of the seed-0 development runs. Never starts an episode."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_run import load_run, require
from online_diagnostics import first_divergence
from async_stm.sim.schedule import digest, dump_csv, read_csv
from async_stm.sim.store import read, verify


def check_trace(row, trace):
    require(all(trace[k] == v for k, v in row.items()), "wrong game or split")
    steps = trace["steps"]
    require(steps and trace["prefill_tokens"] == sum(len(s["prefix"]) for s in steps)
            and trace["decode_tokens"] == sum(len(s["generated"])-1 for s in steps),
            "token accounting")


def windows(events, commits, ends, classes):
    """Partition immediate-submit methods by (left, right], keeping empty cells."""
    require(all(len(c["members"]) == 1 for c in commits) and
            all(e["commit_ms"] == e["finish_ms"] for e in events if e["accepted"]),
            "requires immediate commits")
    steps = {c["members"][0]["packet_id"]: c["step_norm"] for c in commits}
    left = 0
    for label, right in ends:
        for agent in sorted({e["agent"] for e in events}):
            for task in classes:
                part = [e for e in events if e["agent"] == agent and e["task"] == task
                        and left < e["finish_ms"] <= right]
                packets = [e for e in part if e["accepted"]]
                tau = [e["tau_commit"] for e in packets]
                yield dict(window=label, left_ms=left, right_ms=right, agent=agent, task=task,
                           completed=len(part), wins=sum(e["success"] for e in part),
                           valid=sum(e["valid"] for e in part), accepted=len(packets),
                           committed=sum(e["packet_id"] in steps for e in packets),
                           norm_sum=sum(steps[e["packet_id"]] for e in packets),
                           tau_median=np.median(tau) if tau else None,
                           tau_p90=np.percentile(tau, 90) if tau else None)
        left = right


def comparison(row, old, new):
    first = first_divergence(old, new)
    result = dict(game=row["game"], task=row["task"], before=old["success"],
                  after=new["success"], delta=int(new["success"])-int(old["success"]),
                  first_step=first, token_position=None, before_action=None, after_action=None)
    if first:
        a, b = old["steps"][first-1], new["steps"][first-1]
        x, y = a["generated"], b["generated"]
        pos = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
        result.update(token_position=pos+1, before_action=a["raw"], after_action=b["raw"])
    return result


def timing(label, pred, obs):
    pred, obs = np.array(pred), np.array(obs)
    require(pred.shape == obs.shape and obs.size and (obs > 0).all(), "invalid timing panel")
    err = abs(pred-obs)
    return dict(panel=label, n=len(obs), predicted_s=pred.sum()/1000, observed_s=obs.sum()/1000,
                bias_pct=100*(pred.sum()/obs.sum()-1), median_abs_ms=np.median(err),
                p90_relative=np.percentile(err/obs, 90))


def review(root):
    seen = root/"seen"
    out = root/"review"
    out.mkdir(exist_ok=True)
    panel = read_csv(root/"clock/eval_ids.csv")
    require(len({r["game"] for r in panel}) == 12 and
            all(r["split"] == "valid_seen" for r in panel), "bad panel")
    meta = read(seen/"run_manifest.json")
    require(meta["panel"] == digest(root/"clock/eval_ids.csv"), "changed panel")
    cache = {}

    def records(key):
        if key not in cache:
            scores = list(map(json.loads, (seen/"scores"/(key+".jsonl")).read_text().splitlines()))
            require(len(scores) == len(panel), "missing scores")
            traces = []
            for i, (row, score) in enumerate(zip(panel, scores)):
                trace = read(seen/"cache"/key/f"{i:02}.json")
                check_trace(row, trace)
                require(trace["state_hash"] == key and trace["seed"] == 0 and
                        all(trace[k] == v for k, v in score.items()), "cache mismatch")
                traces.append(trace)
            cache[key] = traces
        return cache[key]

    cells, contrasts, cuts = [], [], []
    classes = sorted({r["task"] for r in panel})
    for clock in ("F", "D"):
        for method in ("frozen", "add", "stale"):
            spec = clock+"-"+method
            events, commits, points = load_run(root, spec)
            baseline = records(points[0]["state_hash"])
            ends = [(c["percent"], c["cut_ms"]) for c in points[1:6]]
            if points[-1]["cut_ms"] > ends[-1][1]:
                ends.append(("after_B", points[-1]["cut_ms"]))
            rows = list(windows(events, commits, ends, classes))
            require(sum(r["completed"] for r in rows) == len(events) and
                    sum(r["committed"] for r in rows) == len(commits), "missing events")
            cells.extend(dict(run=spec, **r) for r in rows)
            audit = read(root/spec/"audit.json")
            require(len(audit) == len(points) == 7, "missing cuts")
            for c, a in zip(points, audit):
                require(all(a[k] == v for k, v in c.items()), "cut mismatch")
                cur = records(c["state_hash"])
                cuts.append(dict(run=spec, **{k:v for k,v in a.items() if not isinstance(v, dict)},
                                 seen_wins=sum(t["success"] for t in cur)))
                contrasts.extend(dict(run=spec, point=c["percent"], **comparison(r, x, y))
                                 for r, x, y in zip(panel, baseline, cur))
            if spec == "F-add":
                forks = [dict(run="F-add", point=c["after"], packet=c["members"][0]["packet_id"],
                              **comparison(r, x, y)) for c in commits for r, x, y in
                         zip(panel, records(c["before_hash"]), records(c["state_hash"]))]
                pairs = read_csv(seen/"pairs.csv")
                require(len(pairs) == len(forks) and all(
                    (p["packet"], p["game"], int(p["change"])) == (f["packet"], f["game"], f["delta"])
                    for p, f in zip(pairs, forks)), "fork mismatch")
    dump_csv(out/"windows.csv", cells)
    dump_csv(out/"cuts.csv", cuts)
    dump_csv(out/"seen_actions.csv", contrasts)
    dump_csv(out/"fork_actions.csv", forks)
    print("verified", len(cache), "states,", len(cache)*len(panel), "cached games")
    print("fork changes by outcome", Counter(f["delta"] for f in forks if f["first_step"]))

    # Only the zero-state cache. Repeated hashes do not contribute extra timing samples.
    train, _, _ = load_run(root, "F-frozen")
    obs = [t["prefill_ms"]+t["decode_ms"] for t in baseline]
    rates = read_csv(root/"clock/profiles.csv")[0]
    timings = []
    for label in ("original", "refit"):
        ms_per_token = {}
        for k in ("prefill", "decode"):
            ms_per_token[k] = (1000/float(rates[k+"_tps"]) if label == "original" else
                               sum(e[k+"_ms"] for e in train)/sum(e[k+"_tokens"] for e in train))
        pred = [sum(t[k+"_tokens"]*v for k, v in ms_per_token.items()) for t in baseline]
        timings.append(timing("seen_zero_"+label, pred, obs))
    hold = read_csv(root/"holdout/duration.csv")
    trained = [r for r in hold if r["trained"] == "True"]
    for label, rows, p, q in (("bare_total", hold, "pred_ms", "observed_ms"),
                              ("update_only", trained, "u_est", "u_measured")):
        timings.append(timing(label, [float(r[p]) for r in rows], [float(r[q]) for r in rows]))
    dump_csv(out/"timing.csv", timings)


def reference_prefix(root, n):
    """Read only the first n published checkpoints. Exclude reused games from the ETA."""
    ref = root/"reference3553"
    ids = Path("outputs/dec19/ids.csv")
    manifest = read(ref/"run_manifest.json")
    train = {r["game"]:r for r in read_csv(ids) if r["split"] == "train"}
    order = manifest["order"]
    reuse = read(ref/"reuse.json")["hashes"]
    require(manifest["sha256"][str(ids)] == digest(ids) and
            len(order) == len(train) == 3553 and set(order) == set(train), "train ID mismatch")
    require(len(reuse) == 60 and n > len(reuse) and n <= len(order), "bad prefix size")
    total = Counter(r["task"] for r in train.values())
    counts, wins, new, seconds = Counter(), Counter(), Counter(), Counter()
    for i, game in enumerate(order[:n]):
        path = ref/f"{i:04}.json"
        trace = read(path)
        check_trace(train[game], trace)
        task = trace["task"]
        counts[task] += 1
        wins[task] += trace["success"]
        if i < len(reuse):
            require(digest(path) == reuse[path.name], "bad copied reference")
        else:
            new[task] += 1
            seconds[task] += trace["wall_s"]
    require(new.keys() == total.keys(), "too few fresh games for per-class estimates")
    remaining = total-counts
    eta = sum(remaining[t]*seconds[t]/new[t] for t in remaining)
    result = dict(completed=n, successes=sum(wins.values()), counts=counts, wins=wins,
                  reused=len(reuse), new=new, wall_s=seconds, remaining=remaining,
                  estimated_remaining_h=eta/3600, last_file=path.name,
                  last_mtime=path.stat().st_mtime)
    verify(root/"review"/f"reference_{n}.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-count", type=int, help="audit a fixed train prefix only")
    args = parser.parse_args()
    root = Path("outputs/dec20")
    if args.reference_count is None:
        review(root)
    else:
        reference_prefix(root, args.reference_count)
