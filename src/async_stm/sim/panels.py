"""Validation and deterministic construction of development evaluation panels.

Development strictly locks out `valid_unseen` unless explicitly unlocked after protocol freeze.
"""
import random
from collections import Counter

from async_stm.benchmarks.alfworld.online import NAMES, seed_for

PANEL_FIELDS = ("split", "game", "task", "sha256")


def _row_key(row):
    return tuple(row[k] for k in PANEL_FIELDS)


def validate_panel(
    panel_rows,
    ids_rows=None,
    allowed_splits=("valid_seen",),
    exclude_games=(),
    min_per_class=0,
    expected_count=None,
):
    """Check panel uniqueness, split discipline, disjointness, and manifest integrity."""
    if not panel_rows:
        raise ValueError("empty evaluation panel")
    allowed = set(allowed_splits)
    excluded = set(exclude_games)
    seen_games, seen_hashes = set(), set()
    known = None
    if ids_rows is not None:
        known = {r["game"]: r for r in ids_rows}
        if len(known) != len(ids_rows):
            raise ValueError("duplicate games in ids manifest")

    for row in panel_rows:
        for field in PANEL_FIELDS:
            if not row.get(field):
                raise ValueError(f"missing panel field: {field}")
        split, game, sha = row["split"], row["game"], row["sha256"]
        if split == "valid_unseen" and "valid_unseen" not in allowed:
            raise ValueError("valid_unseen is locked during development")
        if split not in allowed:
            raise ValueError(f"disallowed split in panel: {split}")
        if game in seen_games:
            raise ValueError(f"duplicate game in panel: {game}")
        if sha in seen_hashes:
            raise ValueError(f"duplicate sha256 in panel: {sha}")
        if game in excluded:
            raise ValueError(f"panel overlaps excluded games: {game}")
        if known is not None:
            ref = known.get(game)
            if ref is None or _row_key(ref) != _row_key(row):
                raise ValueError(f"panel row does not match ids manifest: {game}")
        seen_games.add(game)
        seen_hashes.add(sha)

    if expected_count is not None and len(panel_rows) != expected_count:
        raise ValueError(f"expected {expected_count} games in panel, got {len(panel_rows)}")
    counts = Counter(r["task"] for r in panel_rows)
    if min_per_class > 0:
        for task in NAMES:
            if counts[task] < min_per_class:
                raise ValueError(
                    f"panel class {task} has {counts[task]} games, need at least {min_per_class}"
                )
    return panel_rows


def build_dev_panel(
    ids_rows,
    exclude_rows=(),
    per_class=8,
    seed=100,
    split="valid_seen",
    purpose_prefix="dev_panel",
):
    """Deterministically sample a stratified valid_seen panel disjoint from exclude_rows.

    Set `per_class=0` to keep all remaining games in `split` outside `exclude_rows` (interleaved).
    """
    if split != "valid_seen":
        raise ValueError("development panels may only sample from valid_seen")
    if per_class < 0:
        raise ValueError("per_class must be non-negative")
    excluded = {r["game"] for r in exclude_rows}
    train_games = {r["game"] for r in ids_rows if r["split"] == "train"}
    groups = []
    for task in NAMES:
        pool = [
            {k: r[k] for k in PANEL_FIELDS}
            for r in ids_rows
            if r["split"] == split and r["task"] == task and r["game"] not in excluded
        ]
        random.Random(seed_for(seed, f"{purpose_prefix}:{split}", task)).shuffle(pool)
        if per_class and len(pool) < per_class:
            raise ValueError(
                f"insufficient remaining {split} games for {task}: "
                f"have {len(pool)}, need {per_class}"
            )
        groups.append(pool[: per_class or None])
    panel = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
    validate_panel(
        panel,
        ids_rows=ids_rows,
        allowed_splits=("valid_seen",),
        exclude_games=excluded | train_games,
        min_per_class=per_class if per_class > 0 else 1,
    )
    return panel


def panel_summary(panel_rows):
    return dict(
        count=len(panel_rows),
        splits=dict(Counter(r["split"] for r in panel_rows)),
        by_task=dict(sorted(Counter(r["task"] for r in panel_rows).items())),
    )
