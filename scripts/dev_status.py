"""Read-only handoff. Never count precomputed in-flight outcomes as completed."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path("outputs/dec20")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def results(root=ROOT):
    plan = read(root/"clock/manifest.json")
    print("B_ms",plan["budget_ms"],"planned",plan["completed_at_cut"])
    for clock in ("F","D"):
        for method in ("add","frozen","stale"):
            folder = root/f"{clock}-{method}"
            if not folder.exists():
                continue
            cuts = sorted([read(p) for p in (folder/"cuts").glob("0-*.json")],
                          key=lambda c:(c["percent"]=="end",c["cut_ms"]))
            print(folder.name,"sealed",len(list((folder/"sealed").glob("*.json"))),
                  "cuts (%, C, R, v, inflight)",
                  [(c["percent"],c["completed"],c["successes"],c["version"],c["inflight"])
                   for c in cuts])
            if not (folder/"complete.json").exists():
                continue
            done = read(folder/"complete.json")
            events = lines(folder/"episodes.jsonl")
            ages = [e["tau_commit"] for e in events if e["accepted"]]
            print("  T_ms",done["end_ms"],"T/B",round(done["end_ms"]/done["budget_ms"],4),
                  "tau",dict(sorted(Counter(ages).items())),
                  "sender",dict(Counter(e["agent"] for e in events if e["accepted"])),
                  "wall_s",round(sum(e["wall_s"] for e in events),2),
                  "audit",(folder/"audit.json").exists())
            curve = root/"seen"/(folder.name+"_curve.csv")
            if curve.exists():
                with curve.open() as f:
                    rows = list(csv.DictReader(f))
                print("  seen (%,wins,gains,losses)",
                      [(r["percent"],r["wins"],r["gain"],r["loss"]) for r in rows])
    ext = root/"seen/external_reads.jsonl"
    if ext.exists():
        data = lines(ext)
        print("external reads",len(data),"first changed",sum(r["first_changed"] for r in data),
              "nonzero legal",sum(r["legal_max_delta"]>0 for r in data))
        if data:
            print("  mean max legal delta",mean(r["legal_max_delta"] for r in data))
    for path in [root/"seen/forks.json",root/"holdout/validation.json"]:
        if path.exists():
            print(path.name,read(path)["all"])
    print("completed stages",sorted(p.stem for p in (root/"stages").glob("*.json")))
    print("seen games cached across all states",len(list((root/"seen/cache").glob("*/*.json"))))
    for name in ["ref60","holdout","reference3553"]:
        folder=root/name
        if folder.exists():
            print(name,len(list(folder.glob("[0-9][0-9][0-9][0-9].json"))),
                  "reused",len(read(folder/"reuse.json")["hashes"]) if (folder/"reuse.json").exists() else 0)


if __name__ == "__main__":
    results()
