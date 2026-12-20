"""Paired frozen scores and all Add packet forks, preserving ties and zero coverage."""
import argparse
import json
from collections import Counter
from pathlib import Path

from audit_run import load_run, require
from async_stm.sim.schedule import dump_csv, read_csv
from async_stm.sim.store import dump


def paired(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("incomplete pairs")
    changes = [int(after[k])-int(before[k]) for k in before]
    return dict(n=len(before), wins=sum(after.values()), gain=changes.count(1),
                loss=changes.count(-1), tie=changes.count(0), net=sum(changes))


def scores(root, key):
    rows = [json.loads(line) for line in
            (root/"seen/scores"/(key+".jsonl")).read_text().splitlines()]
    panel = read_csv(root/"clock/eval_ids.csv")
    require([r["game"] for r in rows] == [r["game"] for r in panel] and
            all(r["state_hash"] == key for r in rows), "panel mismatch")
    return {r["game"]:r["success"] for r in rows}


def curve(root, spec):
    _, _, cuts = load_run(root, spec)
    before = scores(root, cuts[0]["state_hash"])
    table = []
    for c in cuts:
        after = scores(root, c["state_hash"])
        table.append(dict(run=spec, **c, **paired(before, after)))
    auc = sum((b["cut_ms"]-a["cut_ms"])*(b["wins"]+a["wins"])/2
              for a,b in zip(table[:5],table[1:6])) / (table[5]["cut_ms"] * len(before))
    return table, auc


def relation(src, target):
    if target["task"] != src["task"]:
        return "other_class"
    def obj(row):
        return row["game"].split("/")[0].split("-")[1].lower()
    return "same_class_same_object_type" if obj(src)==obj(target) else "same_class_other_object_type"


def weighted_diff(rows, counts):
    totals = Counter(r["task"] for r in rows)
    if not counts or counts.keys()-totals.keys():
        raise ValueError("receiver coverage gap")
    weights = [counts[r["task"]]/sum(counts.values())/totals[r["task"]] for r in rows]
    out = dict(covered=sum(w > 0 for w in weights))
    for name, value in [("gain",1),("loss",-1),("tie",0)]:
        out[name] = sum(w for w,r in zip(weights,rows) if r["change"] == value)
    out["net"] = out["gain"]-out["loss"]
    return out


def forks(root):
    events, commits, _ = load_run(root,"F-add")
    by_id = {e["packet_id"]:e for e in events if e["valid"]}
    panel = read_csv(root/"clock/eval_ids.csv")
    agents = sorted({e["agent"] for e in events})
    pairs, weighted, per_packet = [], [], []
    for c in commits:
        member, = c["members"]
        source = by_id[member["packet_id"]]
        before = scores(root,c["before_hash"])
        after = scores(root,c["state_hash"])
        common = dict(packet=source["packet_id"], sender=source["agent"],
                      version=c["after"], source_game=source["game"], source_task=source["task"],
                      tau=source["tau_commit"], norm=source["train"]["decoded_norm"])
        per_packet.append(dict(common, **paired(before,after)))
        p = [dict(common, game=g["game"], task=g["task"], relation=relation(source,g),
                  before=before[g["game"]], after=after[g["game"]],
                  change=int(after[g["game"]])-int(before[g["game"]])) for g in panel]
        pairs.extend(p)
        for receiver in agents:
            if receiver == source["agent"]:
                continue
            counts = Counter(e["task"] for e in events if e["agent"] == receiver)
            weighted.append(dict(common, receiver=receiver, **weighted_diff(p, counts)))
    if not pairs:
        raise ValueError("no eligible Add forks")
    output = root/"seen"
    dump_csv(output/"pairs.csv", pairs)
    dump_csv(output/"receivers.csv", weighted)
    dump_csv(output/"packets.csv", per_packet)
    groups = ["all", "same_class_same_object_type", "same_class_other_object_type", "other_class"]
    summary = {}
    for name in groups:
        dist = Counter(r["change"] for r in pairs if name=="all" or r["relation"] == name)
        summary[name] = dict(n=sum(dist.values()), gain=dist[1], loss=dist[-1], tie=dist[0],
                             net=dist[1]-dist[-1])
    summary["mean_by_external_receiver_and_packet"] = {
        k:sum(r[k] for r in weighted)/len(weighted) for k in ("gain","loss","tie","net")}
    dump(output/"forks.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    p.add_argument("--forks", action="store_true")
    args = p.parse_args()
    for spec in args.runs:
        table, auc = curve(args.root, spec)
        dump_csv(args.root/"seen"/(spec+"_curve.csv"), table)
        print(spec, "wins", [r["wins"] for r in table], "auc", auc)
    if args.forks:
        print(forks(args.root))
