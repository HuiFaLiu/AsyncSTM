"""Read-only audit of completed development runs. No model, replay training or unseen data."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import torch
from audit_run import load_run, require
from summarize_seen import curve, paired, scores

from async_stm.sim.schedule import digest, read_csv
from async_stm.sim.server import history_step
from async_stm.sim.store import read


def geometry(packet, history, tau):
    """Compare direction and matched on the SAME input. Do not change the logged Add path."""
    full = projected = 0.0
    for k, (a, b) in packet.items():
        # ||AB||_F^2 = tr(A^T A B B^T). This avoids forming the full 7B residuals.
        a, b = a.double(), b.double()
        gram = a.T @ a
        full += (gram * (b @ b.T)).sum().item()
        if k in history:
            x = b @ history[k][0].double()
            projected += (gram * (x @ x.T)).sum().item()
    require(full > 0 and tau >= 0, "empty packet or negative age")
    rho = projected / full
    require(0 <= rho <= 1 + 1e-5, "invalid projection")
    rho = min(1.0, rho)
    a = 1 / (1 + 0.1 * tau)
    b = a**0.3
    scale = math.sqrt(rho * a * a + (1 - rho) * b * b)
    cosine = (rho * a + (1 - rho) * b) / scale
    return dict(
        coverage=rho,
        angle_deg=math.degrees(math.acos(min(cosine, 1.0))),
        norm_over_stale=scale / a,
        decoded_norm=math.sqrt(full),
    )


def forks(root):
    events, commits, cuts = load_run(root, "F-add")
    head = cuts[0]["state_hash"]
    initial = previous = scores(root, head)
    history, groups, rows = {}, defaultdict(Counter), []
    arrivals = {e["packet_id"]: e for e in events if e["valid"]}
    for version, c in enumerate(commits, 1):
        (member,) = c["members"]
        key = member["packet_id"]
        event = arrivals.pop(key)
        tau = version - 1 - event["base"]
        require(
            c["before_hash"] == head
            and c["after"] == version
            and tau == event["tau_commit"] == member["tau_commit"],
            "chain mismatch",
        )
        head = c["state_hash"]
        current = scores(root, head)
        diff = paired(previous, current)
        previous = current
        groups[tau].update({"packets": 1, **{k: diff[k] for k in ("gain", "loss", "tie")}})
        stem = root / "F-add" / "sealed" / key
        path = stem.with_suffix(".pt")
        require(digest(path) == read(stem.with_suffix(".json"))["payload"], "changed payload")
        packet = torch.load(path, weights_only=True, map_location="cpu")
        row = geometry(packet, history, tau)
        require(
            math.isclose(0.5 * row["decoded_norm"], c["step_norm"], rel_tol=1e-4),
            "decoded norm mismatch",
        )
        rows.append(dict(version=version, tau=tau, **row))
        history = {k: history_step(history.get(k), pair) for k, pair in packet.items()}
    require(not arrivals and head == cuts[-1]["state_hash"], "incomplete chain")
    require(
        sum(g["gain"] - g["loss"] for g in groups.values()) == paired(initial, previous)["net"],
        "adjacent changes do not telescope",
    )
    late = [r for r in rows if r["tau"] > 0]
    return dict(
        by_tau=dict(groups),
        on_add_path=rows,
        positive_tau_median={
            k: median(r[k] for r in late) for k in ("coverage", "angle_deg", "norm_over_stale")
        }
        if late
        else {},
    )


def calibration(root):
    """Confirm the stored trie counts cover the same games and targets as the probes."""
    rows = read_csv(root / "trie_counts.csv")
    games = read_csv(root / "clock/train_ids.csv")
    require(
        len(rows) == len(games) == 30
        and len({r["game"] for r in rows}) == 30
        and {(r["game"], r["task"]) for r in rows} == {(r["game"], r["task"]) for r in games}
        and all(r["success"] in {"True", "False"} for r in rows),
        "calibration games mismatch",
    )
    wins = [r for r in rows if r["success"] == "True"]
    probes = read_csv(root / "clock/update_calibration.csv")
    targets = {r["game"]: int(r["targets"]) for r in probes}
    require(
        len(probes) == len(targets) == len(wins)
        and all(
            int(r["choices"]) >= 0
            and int(r["forced"]) >= 0
            and int(r["choices"]) + int(r["forced"]) == targets.get(r["game"])
            for r in wins
        ),
        "calibration targets mismatch",
    )
    return {k: sum(int(r[k]) for r in wins) for k in ("choices", "forced")}


def check(root):
    plan = read(root / "clock/manifest.json")
    require(plan["seed"] == 0, "expected development seed")
    for name, expected in plan["input_hashes"].items():
        require(digest(root / "clock" / (name + ".csv")) == expected, "plan changed: " + name)
    panel = read_csv(root / "clock/eval_ids.csv")
    require(
        len(panel) == len({r["game"] for r in panel}) == 12
        and all(r["split"] == "valid_seen" for r in panel),
        "expected development panel",
    )
    summaries = {}
    for clock in ("F", "D"):
        for method in ("frozen", "add", "stale"):
            label = f"{clock}-{method}"
            meta = read(root / label / "run_manifest.json")
            require(
                (meta["clock"], meta["method"], meta["seed"]) == (clock, method, plan["seed"]),
                "run identity mismatch",
            )
            table, auc = curve(root, label)
            require(
                [c["percent"] for c in table] == [0, 20, 40, 60, 80, 100, "end"]
                and [c["cut_ms"] for c in table[:6]] == [0, *plan["cut_ms"]]
                and table[6]["completed"] == 30,
                "inconsistent cuts or incomplete run",
            )
            summaries[label] = dict(
                wins=[c["wins"] for c in table[:6]],
                auc=auc,
                budget=[table[5][k] for k in ("completed", "successes", "version")],
                end=[table[6][k] for k in ("completed", "successes", "version")],
            )
    return dict(
        runs=summaries,
        calibration=calibration(root),
        add_diagnostic=forks(root),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/dec20"))
    print(json.dumps(check(p.parse_args().root), indent=2, allow_nan=False))
