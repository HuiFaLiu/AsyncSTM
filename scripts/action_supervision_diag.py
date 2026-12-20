"""CPU-only diagnostic of trie branch positions vs forced continuations on completed traces."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from async_stm.client.action_stm import extract_prompt_commands, trie_allowed
from async_stm.sim.schedule import read_csv
from async_stm.sim.store import dump, read


def analyze_records(tok, records):
    wins = steps = steps_zero_branch = steps_one_cmd = 0
    total_targets = branch_targets = forced_targets = 0
    j0_branch = jgt0_branch = eos_in_valid = branch_at_eos = 0
    branch_factors, per_game_branch = [], []
    by_task_total, by_task_branch = Counter(), Counter()
    for record in records:
        trace = record["trace"] if "trace" in record else record
        if not trace["success"]:
            continue
        wins += 1
        game_branches = 0
        for step in trace["steps"]:
            ids = step["action_ids"]
            if not ids:
                continue
            steps += 1
            choices = step.get("choices") or extract_prompt_commands(tok, step["prefix"])
            if len(choices) == 1:
                steps_one_cmd += 1
            opts = tok(choices, add_special_tokens=False).input_ids
            allowed = trie_allowed(opts, ids, tok.eos_token_id)
            step_branches = 0
            for j, valid in enumerate(allowed):
                total_targets += 1
                by_task_total[trace["task"]] += 1
                if tok.eos_token_id in valid:
                    eos_in_valid += 1
                if len(valid) > 1:
                    branch_targets += 1
                    by_task_branch[trace["task"]] += 1
                    step_branches += 1
                    game_branches += 1
                    branch_factors.append(len(valid))
                    if j == 0:
                        j0_branch += 1
                    else:
                        jgt0_branch += 1
                else:
                    forced_targets += 1
            # Also check whether the chosen action is a strict token prefix of another legal action.
            continuations = [a for a in opts if a[: len(ids)] == ids]
            valid_eos = sorted({
                a[len(ids)] if len(a) > len(ids) else tok.eos_token_id for a in continuations
            })
            if len(valid_eos) > 1:
                branch_at_eos += 1
            if step_branches == 0:
                steps_zero_branch += 1
        per_game_branch.append(game_branches)
    return dict(
        wins=wins,
        accepted_steps=steps,
        steps_single_command=steps_one_cmd,
        steps_zero_branch=steps_zero_branch,
        total_targets=total_targets,
        branch_targets=branch_targets,
        forced_targets=forced_targets,
        branch_ratio=branch_targets / total_targets if total_targets else 0.0,
        forced_ratio=forced_targets / total_targets if total_targets else 0.0,
        j0_branch_targets=j0_branch,
        jgt0_branch_targets=jgt0_branch,
        avg_branch_factor=sum(branch_factors) / len(branch_factors) if branch_factors else 0.0,
        max_branch_factor=max(branch_factors) if branch_factors else 0,
        eos_in_valid_mid_action=eos_in_valid,
        branch_at_eos_steps=branch_at_eos,
        min_branch_per_win=min(per_game_branch) if per_game_branch else 0,
        max_branch_per_win=max(per_game_branch) if per_game_branch else 0,
        by_task={
            t: dict(
                branch=by_task_branch[t],
                total=by_task_total[t],
                branch_ratio=by_task_branch[t] / by_task_total[t],
            )
            for t in sorted(by_task_total)
        },
    )


def analyze_forks(fork_csv):
    rows = read_csv(fork_csv)
    divs = [r for r in rows if r["first_step"]]
    flips = [r for r in divs if int(r["delta"]) != 0]
    return dict(
        total_pairs=len(rows),
        diverged_pairs=len(divs),
        token_positions=dict(sorted(Counter(int(r["token_position"]) for r in divs).items())),
        flip_count=len(flips),
        flip_token_positions=dict(sorted(Counter(int(r["token_position"]) for r in flips).items())),
        flips=[
            dict(
                version=int(r["point"]),
                packet=r["packet"],
                task=r["task"],
                delta=int(r["delta"]),
                first_step=int(r["first_step"]),
                token_position=int(r["token_position"]),
                before_action=r["before_action"],
                after_action=r["after_action"],
            )
            for r in flips
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--constrained-dir", type=Path, default=Path("outputs/dec19/constrained"))
    p.add_argument("--f-add-sealed", type=Path, default=Path("outputs/dec20/F-add/sealed"))
    p.add_argument(
        "--fork-actions", type=Path, default=Path("outputs/dec20/review/fork_actions.csv")
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(os.environ["QWEN_DIR"], local_files_only=True)
    constrained_records = [read(x) for x in sorted(args.constrained_dir.glob("[0-9]*.json"))]
    f_add_records = [read(x) for x in sorted(args.f_add_sealed.glob("A*.json"))]
    result = dict(
        dec19_constrained=analyze_records(tok, constrained_records),
        dec20_f_add=analyze_records(tok, f_add_records),
        dec20_f_add_forks=analyze_forks(args.fork_actions),
    )
    if args.out is not None:
        dump(args.out, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
