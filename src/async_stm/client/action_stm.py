"""Independent episode residuals and action-only AGN (protocol 11, section 7)."""
import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn


class DownProjSTM(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("pulled", torch.zeros_like(base.weight, dtype=torch.float32))
        self.work = nn.Parameter(torch.zeros_like(self.pulled), requires_grad=False)

    def forward(self, x):
        y = self.base(x)
        weight = self.pulled + self.work if self.work.requires_grad else self.pulled
        return y + F.linear(x.float(), weight).to(y.dtype)


def install(model):
    model.requires_grad_(False).eval()
    layers = model.model.layers
    if len(layers) < 2 or any(isinstance(layer.mlp.down_proj, DownProjSTM) for layer in layers):
        raise ValueError("need a fresh model with at least two layers")
    result = {}
    for i in range(len(layers)-2, len(layers)):
        mlp = layers[i].mlp
        mlp.down_proj = DownProjSTM(mlp.down_proj)
        result[i] = mlp.down_proj
    return result


@torch.no_grad()
def pull(heads, state=None):
    if state is not None and set(state) != set(heads):
        raise ValueError("unexpected STM layers")
    for k, m in heads.items():
        if state is None:
            m.pulled.zero_()
        else:
            w = state[k]
            if w.shape != m.pulled.shape or w.dtype != torch.float32 or not w.isfinite().all():
                raise ValueError("invalid STM state")
            m.pulled.copy_(w)
        m.work.requires_grad_(False).zero_()


SUPERVISION_MODES = ("full_vocab", "branch_full_vocab", "branch_admissible")


def extract_prompt_commands(tok, prefix):
    text = tok.decode(prefix, clean_up_tokenization_spaces=False)
    if "\nAvailable commands:\n" not in text or "\nNext command:" not in text:
        raise ValueError("prefix does not contain constrained command menu")
    return text.rsplit("\nAvailable commands:\n", 1)[1].split("\nNext command:", 1)[0].splitlines()


def trie_allowed(options, action_ids, eos_id):
    """For each position j in action_ids, return sorted admissible next-token IDs."""
    active = list(options)
    if not active:
        raise ValueError("empty admissible option set")
    allowed = []
    for j, target in enumerate(action_ids):
        valid = sorted({a[j] if len(a) > j else eos_id for a in active})
        if target not in valid:
            raise ValueError("action token not in admissible trie")
        allowed.append(valid)
        active = [a for a in active if len(a) > j and a[j] == target]
    return allowed


def step_allowed(step, tok=None):
    ids = step["action_ids"]
    if "allowed_tokens" in step and step["allowed_tokens"] is not None:
        allowed = [sorted(set(v)) for v in step["allowed_tokens"]]
        if len(allowed) != len(ids) or any(t not in v for t, v in zip(ids, allowed)):
            raise ValueError("invalid precomputed allowed_tokens")
        return allowed
    if tok is None:
        raise ValueError("branch supervision requires tokenizer or step['allowed_tokens']")
    choices = step.get("choices") or extract_prompt_commands(tok, step["prefix"])
    if step.get("raw") is not None and step["raw"] not in choices:
        raise ValueError("action not in visible admissible menu")
    options = tok(choices, add_special_tokens=False).input_ids
    return trie_allowed(options, ids, tok.eos_token_id)


def _check_supervision(supervision):
    if supervision not in SUPERVISION_MODES:
        raise ValueError(f"unknown supervision mode: {supervision}")


def _chunks_with_allowed(record, supervision="full_vocab", tok=None):
    _check_supervision(supervision)
    if not record["success"]:
        return [], {}, 0
    coords, allowed_map, total_action_tokens = [], {}, 0
    for i, s in enumerate(record["steps"]):
        ids = s["action_ids"]
        if not ids:
            continue
        if (not s["accepted"] or not s["legal"] or not s["prefix"] or
                s["stop"] != "eos" or ids != s["generated"][:-1]):
            raise ValueError("action is not an accepted model output")
        total_action_tokens += len(ids)
        if supervision == "full_vocab":
            coords.extend((i, j) for j in range(len(ids)))
        else:
            allowed = step_allowed(s, tok)
            allowed_map[i] = allowed
            coords.extend((i, j) for j in range(len(ids)) if len(allowed[j]) > 1)
    groups = [coords[i:i+32] for i in range(0, len(coords), 32)]
    if len(groups) > 1 and len(groups[-1]) < 8:
        groups[-2].extend(groups.pop())
    return groups, allowed_map, total_action_tokens


def chunks(record, supervision="full_vocab", tok=None):
    """Coordinates (decision, target index within the generated action)."""
    return _chunks_with_allowed(record, supervision=supervision, tok=tok)[0]


def action_loss(model, step, indices, supervision="full_vocab", allowed_by_pos=None):
    """Original prefix, one causal shift, only selected logits materialized."""
    _check_supervision(supervision)
    ids = step["prefix"] + step["action_ids"]
    x = torch.tensor([ids], device=model.device)
    pos = torch.tensor(indices, device=model.device) + len(step["prefix"])
    hidden = model.model(x[:, :-1], use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[0, pos-1]).float()
    if supervision != "branch_admissible":
        return F.cross_entropy(logits, x[0, pos], reduction="sum")
    if allowed_by_pos is None:
        raise ValueError("branch_admissible requires allowed_by_pos")
    total = logits.new_zeros(())
    for row_idx, j in enumerate(indices):
        allowed = allowed_by_pos[j]
        target = step["action_ids"][j]
        if target not in allowed:
            raise ValueError("target missing from allowed tokens")
        allowed_t = torch.tensor(allowed, device=logits.device, dtype=torch.long)
        target_pos = torch.tensor([allowed.index(target)], device=logits.device, dtype=torch.long)
        total = total + F.cross_entropy(
            logits[row_idx, allowed_t].unsqueeze(0), target_pos, reduction="sum"
        )
    return total


def norm(tensors):
    return math.sqrt(sum(t.norm().item()**2 for t in tensors))


@torch.enable_grad()
def update(model, heads, record, lr=.0015, epochs=2, supervision="full_vocab", tok=None):
    groups, allowed_map, total_action_tokens = _chunks_with_allowed(
        record, supervision=supervision, tok=tok)
    if not groups:
        return None, dict(reason="empty_mask" if record["success"] else "failed",
                          supervision=supervision, total_action_tokens=total_action_tokens)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("expected frozen eval model")
    work = [m.work for m in heads.values()]
    stats = dict(targets=sum(map(len, groups)), blocks=list(map(len, groups)),
                 loss=[], grad_norms=[], replay_tokens=0,
                 supervision=supervision, total_action_tokens=total_action_tokens)
    try:
        for w in work:
            w.requires_grad_(True)
        for _ in range(epochs):
            accum = [torch.zeros_like(w) for w in work]
            norms, total = [], 0.
            for block in groups:
                by_step = defaultdict(list)
                for i, j in block:
                    by_step[i].append(j)
                for i, js in by_step.items():
                    step = record["steps"][i]
                    stats["replay_tokens"] += len(step["prefix"])+len(step["action_ids"])-1
                    loss = action_loss(
                        model, step, js, supervision=supervision,
                        allowed_by_pos=allowed_map.get(i))
                    total += loss.item()
                    (loss / len(block)).backward()
                n = norm(w.grad for w in work)
                if not math.isfinite(n):
                    raise FloatingPointError("nonfinite gradient")
                norms.append(n)
                for g, w in zip(accum, work):
                    g.add_(w.grad, alpha=1/(n+1e-8))
                    w.grad = None
            stats["grad_norms"].append(norms)
            stats["loss"].append(total/stats["targets"])
            scale = sum(norms)/len(groups)**2
            magnitude = scale * norm(accum)
            if magnitude:
                with torch.no_grad():
                    for w, g in zip(work, accum):
                        w.add_(g, alpha=-lr*scale*min(1., 10/magnitude))
        stats["norm"] = norm(work)
        if not stats["norm"]:
            return None, dict(stats, reason="zero")
        return {k: m.work.detach().clone() for k, m in heads.items()}, stats
    finally:
        for w in work:
            w.grad = None
            w.requires_grad_(False).zero_()


def decode(packet, device):
    return {k: a.to(device, torch.float32) @ b.to(device, torch.float32)
            for k, (a, b) in packet.items()}


@torch.no_grad()
def pack(delta, seed, rank=16):
    """Randomized truncated SVD, bounded memory. Factors travel as fp16."""
    packet = {}
    device = next(iter(delta.values())).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for k, matrix in sorted(delta.items()):
            if not matrix.isfinite().all():
                raise FloatingPointError("nonfinite residual")
            r = min(*matrix.shape, rank)
            u, s, v = torch.svd_lowrank(matrix, q=min(*matrix.shape, 2*r), niter=3)
            a, b = (u[:, :r] * s[:r]).half(), v[:, :r].T.half()
            if not (a.isfinite().all() and b.isfinite().all()):
                raise FloatingPointError("nonfinite payload")
            packet[k] = (a.contiguous().cpu(), b.contiguous().cpu())
    return packet


def compression_stats(delta, packet):
    restored = decode(packet, next(iter(delta.values())).device)
    return dict(bytes=sum(t.numel()*t.element_size() for pair in packet.values() for t in pair),
                rel_error=norm(delta[k]-restored[k] for k in delta)/norm(delta.values()),
                decoded_norm=norm(restored.values()))
