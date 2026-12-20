"""Continue exactly the same reference order after dev30. No resampling or rerunning."""
import argparse
import os
import sys
from pathlib import Path

from async_stm.benchmarks.alfworld.online import sample
from async_stm.sim.schedule import digest, read_csv
from async_stm.sim.store import read, verify


def prepare(ids, first, out, per_class):
    meta = read(first/"run_manifest.json")
    order = sample(read_csv(ids), "train", per_class, 0)
    if (meta["seed"] != 0 or meta["split"] != "train" or
            [r["game"] for r in order[:len(meta["order"])]] != meta["order"]):
        raise RuntimeError("changed reference ordering")
    if not per_class and len(order) != 3553:
        raise ValueError("incomplete train manifest")
    for key, sha in meta["sha256"].items():
        if digest(key) != sha:
            raise RuntimeError("reference input changed: "+key)
    script = str(Path("scripts/reference_constrained.py").resolve())
    if script not in meta["sha256"] or str(ids) not in meta["sha256"]:
        raise RuntimeError("wrong script or ID file")
    hashes = {}
    for i, row in enumerate(order[:len(meta["order"])]):
        filename = f"{i:04}.json"
        src = first/filename
        record = read(src)
        if not all(record[k] == v for k, v in row.items()):
            raise ValueError("wrong reuse ID")
        hashes[filename] = digest(src)
    verify(out/"reuse.json", dict(source=str(first), hashes=hashes,
                                 manifest=digest(first/"run_manifest.json")))
    for filename, sha in hashes.items():
        dst = out/filename
        if not dst.exists():
            temp = dst.with_suffix(".tmp")
            temp.write_bytes((first/filename).read_bytes())
            temp.replace(dst)
        if digest(dst) != sha:
            raise ValueError("prior reference changed")
    print("verified prior records", len(hashes), "target", len(order), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extend", choices=["holdout","full"], required=True)
    args = p.parse_args()
    ids = Path("outputs/dec19/ids.csv")
    if args.extend == "holdout":
        first, out, n = Path("outputs/dec19/constrained"), Path("outputs/dec20/ref60"), 10
    else:
        first, out, n = Path("outputs/dec20/ref60"), Path("outputs/dec20/reference3553"), 0
    prepare(ids, first, out, n)
    os.execv(sys.executable, [sys.executable, "-u", "scripts/reference_constrained.py",
             "--ids", str(ids), "--out", str(out), "--seed", "0", "--per-class", str(n)])
