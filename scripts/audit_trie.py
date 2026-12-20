"""How many supervised action tokens actually had other admissible alternatives?"""
import os
from pathlib import Path

from transformers import AutoTokenizer
from frozen_seen import online_prompt_commands

from async_stm.sim.schedule import dump_csv
from async_stm.sim.store import read


def counts(tok, step):
    choices = online_prompt_commands(tok, step["prefix"])
    options = tok(choices, add_special_tokens=False).input_ids
    if step["raw"] not in choices:
        raise ValueError("action not in visible menu")
    free = forced = 0
    for j, target in enumerate(step["action_ids"]):
        valid = {a[j] if len(a) > j else tok.eos_token_id for a in options}
        if target not in valid:
            raise ValueError("impossible token")
        if len(valid) == 1:
            forced += 1
        else:
            free += 1
        options = [a for a in options if len(a) > j and a[j] == target]
    return free, forced


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(os.environ["QWEN_DIR"], local_files_only=True)
    data = []
    for path in sorted(Path("outputs/dec19/constrained").glob("[0-9]*.json")):
        r = read(path)
        values = [counts(tok, s) for s in r["steps"]]
        data.append(dict(game=r["game"], task=r["task"], success=r["success"],
                         choices=sum(free for free,_ in values), forced=sum(x for _,x in values),
                         repeats=len(values)-len({s["raw"] for s in r["steps"]})))
    dump_csv(Path("outputs/dec20/trie_counts.csv"), data)
    print({k:sum(r[k] for r in data if r["success"]) for k in ("choices", "forced")})
