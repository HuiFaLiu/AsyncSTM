"""Paired frozen scores, Local-only per-agent summaries, sharing attribution, and Add forks."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_run import load_run, require
from frozen_seen import panel_fingerprint

from async_stm.sim.schedule import dump_csv, read_csv
from async_stm.sim.store import dump


def paired(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("incomplete pairs")
    changes = [int(after[k])-int(before[k]) for k in before]
    return dict(n=len(before), wins=sum(after.values()), gain=changes.count(1),
                loss=changes.count(-1), tie=changes.count(0), net=sum(changes))


def _resolve_panel_and_seen(root, panel=None, seen=None, plan=None):
    plan_dir = plan if plan is not None else root/"clock"
    panel_rows = panel if isinstance(panel, list) else read_csv(
        panel if panel is not None else plan_dir/"eval_ids.csv")
    seen_dir = seen if seen is not None else root/"seen"
    return panel_rows, seen_dir


def scores(root, key, panel=None, seen=None, plan=None):
    panel_rows, seen_dir = _resolve_panel_and_seen(root, panel=panel, seen=seen, plan=plan)
    panel_id = panel_fingerprint(panel_rows)
    scoped = seen_dir/"scores"/panel_id/(key+".jsonl")
    legacy = seen_dir/"scores"/(key+".jsonl")
    path = scoped if scoped.exists() else legacy
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require([r["game"] for r in rows] == [r["game"] for r in panel_rows] and
            all(r["state_hash"] == key for r in rows), "panel mismatch")
    return {r["game"]:r["success"] for r in rows}


def _single_chain_curve(root, spec, cuts, panel_rows, seen_dir):
    before = scores(root, cuts[0]["state_hash"], panel=panel_rows, seen=seen_dir)
    table = []
    for c in cuts:
        after = scores(root, c["state_hash"], panel=panel_rows, seen=seen_dir)
        table.append(dict(run=spec, **c, **paired(before, after)))
    auc = sum((b["cut_ms"]-a["cut_ms"])*(b["wins"]+a["wins"])/2
              for a,b in zip(table[:5],table[1:6])) / (table[5]["cut_ms"] * len(before))
    return table, auc


def curve(root, spec, panel=None, seen=None, plan=None):
    panel_rows, seen_dir = _resolve_panel_and_seen(root, panel=panel, seen=seen, plan=plan)
    _, _, cuts = load_run(root, spec)
    agents = sorted({c["agent"] for c in cuts})
    if agents == [0]:
        return _single_chain_curve(root, spec, cuts, panel_rows, seen_dir)
    # Local-only: summarize strictly per agent first, never averaging weights.
    per_agent_rows, by_agent_auc = [], {}
    by_cut = defaultdict(list)
    for a in agents:
        agent_cuts = [c for c in cuts if c["agent"] == a]
        table, auc = _single_chain_curve(root, spec, agent_cuts, panel_rows, seen_dir)
        by_agent_auc[a] = auc
        per_agent_rows.extend(table)
        for row in table:
            by_cut[row["percent"]].append(row)
    summary_rows = []
    for pct in (0, 20, 40, 60, 80, 100, "end"):
        group = by_cut[pct]
        n = group[0]["n"]
        wins = [r["wins"] for r in group]
        nets = [r["net"] for r in group]
        summary_rows.append(dict(
            run=spec,
            percent=pct,
            cut_ms=group[0]["cut_ms"],
            agents=len(group),
            n=n,
            mean_wins=sum(wins)/len(group),
            min_wins=min(wins),
            max_wins=max(wins),
            mean_tsr=sum(wins)/(len(group)*n),
            min_tsr=min(wins)/n,
            max_tsr=max(wins)/n,
            mean_net=sum(nets)/len(group),
            min_net=min(nets),
            max_net=max(nets),
            mean_completed=sum(r["completed"] for r in group)/len(group),
            mean_packets=sum(r["packets"] for r in group)/len(group),
            mean_version=sum(r["version"] for r in group)/len(group),
            max_version=max(r["version"] for r in group),
        ))
    aucs = list(by_agent_auc.values())
    meta = dict(
        mean_auc=sum(aucs)/len(aucs),
        min_auc=min(aucs),
        max_auc=max(aucs),
        by_agent_auc=by_agent_auc,
        by_cut=summary_rows,
    )
    return per_agent_rows, meta


def compare_shared_vs_local(root, shared_spec, local_spec, panel=None, seen=None, plan=None):
    """Compare shared STM against each agent's private Local-only STM with experience counts."""
    panel_rows, seen_dir = _resolve_panel_and_seen(root, panel=panel, seen=seen, plan=plan)
    _, _, shared_cuts = load_run(root, shared_spec)
    _, _, local_cuts = load_run(root, local_spec)
    require({c["agent"] for c in shared_cuts} == {0}, "shared_spec must have global state")
    agents = sorted({c["agent"] for c in local_cuts})
    require(agents and 0 not in agents, "local_spec must have per-agent states")
    shared_by_pct = {c["percent"]: c for c in shared_cuts}
    local_by_pct = defaultdict(dict)
    for c in local_cuts:
        local_by_pct[c["percent"]][c["agent"]] = c

    rows, per_agent_detail = [], []
    n = len(panel_rows)
    for pct in (0, 20, 40, 60, 80, 100, "end"):
        sc = shared_by_pct[pct]
        l_map = local_by_pct[pct]
        require(sorted(l_map) == agents, f"missing local agents at cut {pct}")
        if pct != "end":
            require(all(l_map[a]["cut_ms"] == sc["cut_ms"] for a in agents),
                    f"mismatched budget cut_ms at {pct}")
        s_scores = scores(root, sc["state_hash"], panel=panel_rows, seen=seen_dir)
        s_wins = sum(s_scores.values())
        l_wins, l_versions, l_packets, l_completed = [], [], [], []
        for a in agents:
            lc = l_map[a]
            l_scores = scores(root, lc["state_hash"], panel=panel_rows, seen=seen_dir)
            diff = paired(l_scores, s_scores)
            l_wins.append(sum(l_scores.values()))
            l_versions.append(lc["version"])
            l_packets.append(lc["packets"])
            l_completed.append(lc["completed"])
            per_agent_detail.append(dict(
                shared=shared_spec, local=local_spec, percent=pct, agent=a,
                shared_wins=s_wins, local_wins=sum(l_scores.values()),
                shared_version=sc["version"], local_version=lc["version"],
                shared_packets=sc["packets"], local_packets=lc["packets"],
                shared_completed=sc["completed"], local_completed=lc["completed"],
                **diff,
            ))
        mean_lw = sum(l_wins)/len(agents)
        rows.append(dict(
            shared=shared_spec,
            local=local_spec,
            percent=pct,
            cut_ms=sc["cut_ms"],
            n=n,
            shared_wins=s_wins,
            shared_tsr=s_wins/n,
            shared_completed=sc["completed"],
            shared_packets=sc["packets"],
            shared_version=sc["version"],
            local_mean_wins=mean_lw,
            local_min_wins=min(l_wins),
            local_max_wins=max(l_wins),
            local_mean_tsr=mean_lw/n,
            local_min_tsr=min(l_wins)/n,
            local_max_tsr=max(l_wins)/n,
            local_mean_completed=sum(l_completed)/len(agents),
            local_mean_packets=sum(l_packets)/len(agents),
            local_mean_version=sum(l_versions)/len(agents),
            local_max_version=max(l_versions),
            delta_vs_local_mean_wins=s_wins - mean_lw,
            delta_vs_local_mean_tsr=(s_wins - mean_lw)/n,
            delta_vs_local_best_wins=s_wins - max(l_wins),
        ))
    tag = f"{shared_spec}_vs_{local_spec}"
    dump_csv(seen_dir/(tag+".csv"), rows)
    dump(seen_dir/(tag+".json"), dict(summary=rows, per_agent=per_agent_detail))
    return rows, per_agent_detail


def relation(src, target):
    if target["task"] != src["task"]:
        return "other_class"
    def obj(row):
        return row["game"].split("/")[0].split("-")[1].lower()
    if obj(src) == obj(target):
        return "same_class_same_object_type"
    return "same_class_other_object_type"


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


def forks(root, run_spec="F-add", panel=None, seen=None, plan=None):
    panel_rows, seen_dir = _resolve_panel_and_seen(root, panel=panel, seen=seen, plan=plan)
    events, commits, _ = load_run(root, run_spec)
    by_id = {e["packet_id"]:e for e in events if e["valid"]}
    agents = sorted({e["agent"] for e in events})
    pairs, weighted, per_packet = [], [], []
    for c in commits:
        member, = c["members"]
        source = by_id[member["packet_id"]]
        before = scores(root, c["before_hash"], panel=panel_rows, seen=seen_dir)
        after = scores(root, c["state_hash"], panel=panel_rows, seen=seen_dir)
        common = dict(packet=source["packet_id"], sender=source["agent"],
                      version=c["after"], source_game=source["game"], source_task=source["task"],
                      tau=source["tau_commit"], norm=source["train"]["decoded_norm"])
        per_packet.append(dict(common, **paired(before,after)))
        p = [dict(common, game=g["game"], task=g["task"], relation=relation(source,g),
                  before=before[g["game"]], after=after[g["game"]],
                  change=int(after[g["game"]])-int(before[g["game"]])) for g in panel_rows]
        pairs.extend(p)
        for receiver in agents:
            if receiver == source["agent"]:
                continue
            counts = Counter(e["task"] for e in events if e["agent"] == receiver)
            weighted.append(dict(common, receiver=receiver, **weighted_diff(p, counts)))
    if not pairs:
        raise ValueError("no eligible Add forks")
    dump_csv(seen_dir/"pairs.csv", pairs)
    dump_csv(seen_dir/"receivers.csv", weighted)
    dump_csv(seen_dir/"packets.csv", per_packet)
    groups = ["all", "same_class_same_object_type", "same_class_other_object_type", "other_class"]
    summary = {}
    for name in groups:
        dist = Counter(r["change"] for r in pairs if name=="all" or r["relation"] == name)
        summary[name] = dict(n=sum(dist.values()), gain=dist[1], loss=dist[-1], tie=dist[0],
                             net=dist[1]-dist[-1])
    summary["mean_by_external_receiver_and_packet"] = {
        k:sum(r[k] for r in weighted)/len(weighted) for k in ("gain","loss","tie","net")}
    dump(seen_dir/"forks.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    p.add_argument("--plan", type=Path, default=None)
    p.add_argument("--panel", type=Path, default=None)
    p.add_argument("--seen", type=Path, default=None)
    p.add_argument("--forks-run", default="F-add")
    p.add_argument("--forks", action="store_true")
    p.add_argument("--compare-local", nargs=2, metavar=("SHARED", "LOCAL"))
    args = p.parse_args()
    seen_dir = args.seen if args.seen is not None else args.root/"seen"
    for spec in args.runs:
        table, meta = curve(args.root, spec, panel=args.panel, seen=seen_dir, plan=args.plan)
        dump_csv(seen_dir/(spec+"_curve.csv"), table)
        if isinstance(meta, dict):
            dump_csv(seen_dir/(spec+"_summary.csv"), meta["by_cut"])
            dump(seen_dir/(spec+"_summary.json"), meta)
            print(spec, "mean_wins", [round(r["mean_wins"], 3) for r in meta["by_cut"]],
                  "mean_auc", round(meta["mean_auc"], 4))
        else:
            print(spec, "wins", [r["wins"] for r in table], "auc", meta)
    if args.compare_local:
        rows, _ = compare_shared_vs_local(
            args.root, args.compare_local[0], args.compare_local[1],
            panel=args.panel, seen=seen_dir, plan=args.plan)
        print("compare", args.compare_local,
              [(r["percent"], r["shared_wins"], round(r["local_mean_wins"], 3),
                round(r["delta_vs_local_mean_wins"], 3)) for r in rows])
    if args.forks:
        print(forks(args.root, run_spec=args.forks_run, panel=args.panel,
                    seen=seen_dir, plan=args.plan))
