"""Development variant. Greedy decoding over the current admissible action trie."""
import time
import torch

from .online import SYSTEM, environment

RULES = SYSTEM + (
    " Game controls: go to a location to see its contents. Take an object to hold it. "
    "Move a held object to place it. Cleaning uses a sinkbasin, heating a microwave, "
    "cooling a fridge. Use a lamp while holding the item to inspect it in light. "
    "Only one object can be held. You can travel directly to a new location."
)


def prompt(tok, history, available):
    tail = "\nGoal: " + history[0].split("Your task is to:")[-1].strip()
    tail += "\nAvailable commands:\n" + "\n".join(available) + "\nNext command:"
    kept = history.copy()
    while True:
        ids = tok.apply_chat_template([
            {"role": "system", "content": RULES},
            {"role": "user", "content": "\n".join(kept) + tail}
        ], add_generation_prompt=True, tokenize=True)
        if len(ids) <= 4096:
            return ids, len(history)-len(kept)
        if len(kept) <= 2:
            raise ValueError("context overflow")
        kept.pop(1)


@torch.inference_mode()
def generate(model, tok, ids, available):
    trie = {}
    for cmd, tokens in zip(available, tok(available, add_special_tokens=False).input_ids):
        if tok.decode(tokens) != cmd or not tokens or len(tokens) >= 64:
            raise ValueError(f"unsupported action: {cmd}")
        node = trie
        for token in tokens:
            node = node.setdefault(token, {})
        node[tok.eos_token_id] = {}
    x = torch.tensor([ids], device=model.device)
    torch.cuda.synchronize()
    t = time.perf_counter()
    cache = None
    gen = []
    node = trie
    while node:
        result = model(x, use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = result.past_key_values
        allowed = sorted(node)
        token = allowed[result.logits[0, -1, allowed].argmax().item()]
        gen.append(token)
        if len(gen) == 1:
            first = time.perf_counter()
        node = node[token]
        x = torch.tensor([[token]], device=model.device)
    end = time.perf_counter()
    if not gen or gen[-1] != tok.eos_token_id:
        raise ValueError("empty action space")
    return gen, (first-t)*1000, (end-first)*1000


def episode(model, tok, row, seed):
    start = time.perf_counter()
    env = environment(row, seed)
    steps = []
    try:
        obs = env.reset()
        history = [obs.feedback]
        for _ in range(50):
            choices = sorted(obs.admissible_commands)
            ids, dropped = prompt(tok, history, choices)
            gen, p_ms, d_ms = generate(model, tok, ids, choices)
            action = tok.decode(gen[:-1])
            assert action in choices
            obs, _, done = env.step(action)
            accepted = "nothing happens" not in obs.feedback.lower()
            steps.append(dict(prefix=ids, generated=gen, action_ids=gen[:-1] if accepted else [],
                              raw=action, legal=True, accepted=accepted, feedback=obs.feedback,
                              dropped=dropped, prefill_tokens=len(ids), reused=0,
                              decode_tokens=len(gen)-1, prefill_ms=p_ms, decode_ms=d_ms, stop="eos"))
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
