"""Build and validate independent valid_seen development evaluation panels (CPU-only)."""
import argparse
import json
from pathlib import Path

from async_stm.sim.panels import build_dev_panel, panel_summary, validate_panel
from async_stm.sim.schedule import digest, dump_csv, read_csv
from async_stm.sim.store import verify


def create_panel(ids_path, out_csv, exclude_paths=(), per_class=8, seed=100):
    ids_rows = read_csv(ids_path)
    exclude_rows = []
    exclude_hashes = {}
    for path in exclude_paths:
        rows = read_csv(path)
        exclude_rows.extend(rows)
        exclude_hashes[str(path)] = digest(path)
    panel = build_dev_panel(ids_rows, exclude_rows=exclude_rows, per_class=per_class, seed=seed)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    dump_csv(tmp, panel)
    if out_csv.exists() and digest(out_csv) != digest(tmp):
        tmp.unlink()
        raise RuntimeError(f"existing panel differs: {out_csv}")
    tmp.replace(out_csv)
    meta = dict(
        ids=str(ids_path),
        ids_sha256=digest(ids_path),
        excluded=exclude_hashes,
        excluded_count=len({r["game"] for r in exclude_rows}),
        seed=seed,
        per_class=per_class,
        panel_sha256=digest(out_csv),
        **panel_summary(panel),
    )
    verify(out_csv.with_suffix(".manifest.json"), meta)
    return panel, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", type=Path, default=Path("outputs/dec19/ids.csv"))
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--per-class", type=int, default=8, help="0 keeps all remaining valid_seen")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if args.check_only:
        ids_rows = read_csv(args.ids)
        excluded = {r["game"] for path in args.exclude for r in read_csv(path)}
        panel = read_csv(args.out)
        validate_panel(panel, ids_rows=ids_rows, exclude_games=excluded)
        out = dict(path=str(args.out), sha256=digest(args.out), **panel_summary(panel))
        print(json.dumps(out, indent=2))
        return
    _, meta = create_panel(
        args.ids, args.out, args.exclude, per_class=args.per_class, seed=args.seed
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
