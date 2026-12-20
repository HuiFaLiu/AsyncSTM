"""Protocol 11. The policy sees public text and admissible commands only."""
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / "configs/benchmarks/alfworld_base.yaml"
NAMES = ("Pick", "Look", "Clean", "Heat", "Cool", "Pick2")
SYSTEM = (
    "You control a household robot in a text game. Complete the task efficiently. "
    "Reply with exactly one command copied verbatim from Available commands. "
    "No explanation or punctuation. Remember what you have already searched. "
    "Search new plausible places if the object is missing. Open closed containers "
    "to see inside. Do not repeat fruitless actions. Keep track of what you carry."
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seed_for(seed, game, purpose):
    return int(digest(json.dumps([seed, game, purpose]).encode())[:8], 16)


def manifest(out):
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv, TASK_TYPES

    config = yaml.safe_load(CONFIG.read_text())
    keys = dict(zip(TASK_TYPES.values(), NAMES))
    rows = []
    for split, kind, field in [
        ("train", "train", "data_path"),
        ("valid_seen", "eval_in_distribution", "eval_id_data_path"),
        ("valid_unseen", "eval_out_of_distribution", "eval_ood_data_path"),
    ]:
        folder = Path(os.path.expandvars(config["dataset"][field]))
        games = AlfredTWEnv(config, train_eval=kind).game_files
        for path in sorted(map(Path, games)):
            game = str(path.relative_to(folder))
            rows.append(dict(split=split, game=game, task=keys[game.split("-")[0]],
                             sha256=digest(path.read_bytes())))
    with (ROOT / "docs/verification/arrival_study/seed0_schedule.csv").open() as f:
        known = sorted((r["game"], r["task"]) for r in csv.DictReader(f))
    if known != sorted((r["game"], r["task"]) for r in rows if r["split"] == "train"):
        raise ValueError("training set mismatch")
    for key in ("sha256", "game"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"duplicate {key}")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "ids.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample(rows, split, per_class, seed):
    groups = []
    for task in NAMES:
        pool = [r for r in rows if r["split"] == split and r["task"] == task]
        random.Random(seed_for(seed, split, task)).shuffle(pool)
        if per_class and len(pool) < per_class:
            raise ValueError(f"insufficient games for {task}")
        groups.append(pool[:per_class or None])
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]


def environment(row, seed):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

    game = row["game"]
    path = Path(os.environ["ALFWORLD_DATA"]) / "json_2.1.1" / row["split"] / game
    if digest(path.read_bytes()) != row["sha256"]:
        raise ValueError(f"game changed: {game}")
    value = seed_for(seed, game, "env")
    random.seed(value)
    np.random.seed(value)
    # Same wrappers as AlfredTWEnv in DQN mode, fixed game, no expert or batch workers.
    env = textworld.start(str(path), request_infos=textworld.EnvInfos(
        won=True, admissible_commands=True), wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])
    env.seed(value)
    return env


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = os.environ["QWEN_DIR"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True).eval().requires_grad_(False)
    assert len(model.model.layers) == 28
    assert all(l.mlp.down_proj.weight.shape == (3584, 18944) for l in model.model.layers[-2:])
    return model, tok


def prompt(tok, history, available):
    tail = "\nAvailable commands: " + " | ".join(available)
    # Whole turns only. Preserve the original task and most recent observation.
    kept = history.copy()
    while True:
        ids = tok.apply_chat_template([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join(kept) + tail}
        ], add_generation_prompt=True, tokenize=True)
        if len(ids) <= 4096:
            return ids, len(history) - len(kept)
        if len(kept) <= 2:
            raise ValueError("current observation too long")
        kept.pop(1)


@torch.inference_mode()
def generate(model, ids, stop):
    x = torch.tensor([ids], device=model.device)
    torch.cuda.synchronize()
    t = time.perf_counter()
    result = model(x, use_cache=True, logits_to_keep=1)
    token = result.logits[0, -1].argmax().item()
    generated = [token]
    first = time.perf_counter()
    while token not in stop and len(generated) < 64:
        result = model(torch.tensor([[token]], device=model.device), use_cache=True,
                       past_key_values=result.past_key_values, logits_to_keep=1)
        token = result.logits[0, -1].argmax().item()
        generated.append(token)
    end = time.perf_counter()
    return generated, (first-t)*1000, (end-first)*1000 if len(generated)>1 else 0.


def episode(model, tok, row, seed):
    start = time.perf_counter()
    env = environment(row, seed)
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    steps = []
    try:
        obs = env.reset()
        history = [obs.feedback]
        for _ in range(50):
            choices = sorted(obs.admissible_commands)
            ids, dropped = prompt(tok, history, choices)
            gen, p_ms, d_ms = generate(model, ids, stop)
            ended = gen[-1] in stop
            target = gen[:-1] if ended else gen
            raw = tok.decode(target, clean_up_tokenization_spaces=False)
            action = raw.strip()
            legal = action in choices
            obs, _, done = env.step(action if legal else "invalid command")
            accepted = legal and "nothing happens" not in obs.feedback.lower()
            # Do not supervise a partial command, explanation, whitespace or stop marker.
            train_ids = target if accepted and ended and raw == action else []
            steps.append(dict(prefix=ids, generated=gen, action_ids=train_ids, raw=raw,
                              legal=legal, accepted=accepted, feedback=obs.feedback,
                              dropped=dropped, prefill_tokens=len(ids), reused=0,
                              decode_tokens=len(gen)-1, prefill_ms=p_ms, decode_ms=d_ms,
                              stop="eos" if ended else "limit"))
            history.append(f"> {action}\n{obs.feedback}")
            if done:
                break
        return dict(**row, success=bool(obs.won), steps=steps, initial=history[0],
                    reason="won" if obs.won else ("done" if done else "limit"),
                    wall_s=time.perf_counter()-start, **{
                        k: sum(s[k] for s in steps) for k in
                        ("prefill_tokens", "decode_tokens", "prefill_ms", "decode_ms")})
    finally:
        env.close()
