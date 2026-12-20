"""Independent numerical checks for AsyncSTM protocol 11 and the development audit."""
import math
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from async_stm.client import action_stm as stm
from async_stm.sim.server import Server


def test_two_step_agn_matches_full_hf_masked_loss():
    """Independent HF labels, per-block means, global layer norm and two SGD steps."""
    torch.manual_seed(5)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=40,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
            attn_implementation="eager",
        )
    ).eval()
    heads = stm.install(model)
    initial = {i: torch.randn_like(h.pulled) * 0.002 for i, h in heads.items()}
    stm.pull(heads, initial)
    steps = []
    for n, accepted in [(26, True), (4, False), (44, True)]:
        ids = torch.randint(1, 39, (n,)).tolist()
        steps.append(
            dict(
                prefix=[13, 9, 11],
                generated=ids + [0],
                legal=True,
                accepted=accepted,
                stop="eos",
                action_ids=ids if accepted else [],
            )
        )
    actual, stats = stm.update(model, heads, dict(steps=steps, success=True))
    assert stats["blocks"] == [32, 38]
    work = [h.work.requires_grad_() for h in heads.values()]
    # The second action is rejected. The third spans the block boundary.
    for iteration in range(2):
        gradients, total = [], 0.0
        for parts in ([(0, 0, 26), (2, 0, 6)], [(2, 6, 44)]):
            summed = 0.0
            size = 0
            for i, start, end in parts:
                x = torch.tensor([steps[i]["prefix"] + steps[i]["action_ids"]])
                labels = torch.full_like(x, -100)
                labels[:, 3 + start : 3 + end] = x[:, 3 + start : 3 + end]
                summed = summed + model(x, labels=labels, use_cache=False).loss * (end - start)
                size += end - start
            total += summed.item()
            grad = torch.autograd.grad(summed / size, work)
            gradients.append(torch.cat([g.flatten() for g in grad]))
        assert stats["loss"][iteration] == pytest.approx(total / 70, rel=1e-6)
        g = torch.stack(gradients)
        sizes = g.norm(dim=1, keepdim=True)
        expected = sizes.mean() * (g / (sizes + 1e-8)).mean(dim=0)
        expected *= min(1.0, 10 / expected.norm().item())
        with torch.no_grad():
            for w, block in zip(work, expected.split([m.numel() for m in work])):
                w.sub_(0.0015 * block.view_as(w))
    for k, h in heads.items():
        torch.testing.assert_close(actual[k], h.work, atol=1e-8, rtol=1e-5)
        assert torch.equal(h.pulled, initial[k])


def test_forced_token_has_zero_conditional_loss_not_zero_full_vocab_loss():
    scores = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    for allowed in ([0], [0, 1]):
        full = -scores.log_softmax(0)[0]
        conditional = -scores[allowed].log_softmax(0)[0]
        mass = scores.softmax(0)[allowed].sum()
        torch.testing.assert_close(full, conditional - mass.log())
        if len(allowed) == 1:
            assert torch.autograd.grad(conditional, scores)[0].norm() == 0
            assert torch.autograd.grad(full, scores)[0].norm() > 0


@pytest.mark.parametrize("tau", [0, 1, 2])
def test_thin_factor_diagnostic_matches_dense_server(monkeypatch, tau):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from protocol_checks import geometry

    torch.manual_seed(14)
    zero = {0: torch.zeros(5, 11), 1: torch.zeros(8, 12)}
    direction, matched = [Server(mode, zero) for mode in ("direction", "matched")]

    def packet():
        return {
            k: (torch.randn(w.size(0), 2).half(), torch.randn(2, w.size(1)).half())
            for k, w in zero.items()
        }

    for version in range(4):
        event = dict(packet_id=version, base=version, finish_ms=version)
        factors = packet()
        for server in [direction, matched]:
            server.commit(0, [(event, factors, None)], version)
    factors = packet()
    pred = geometry(factors, direction.history, tau)
    event = dict(packet_id=4, base=4 - tau, finish_ms=4)
    steps = []
    for server in [direction, matched]:
        before = server.read(0)[2]
        diag = server.commit(0, [(event, factors, None)], 4)
        assert diag["coverage"] == pytest.approx(pred["coverage"], abs=2e-6)
        steps.append(
            torch.cat([(server.read(0)[2][k] - w).double().flatten() for k, w in before.items()])
        )
    x, y = steps
    torch.testing.assert_close(x.norm(), y.norm(), rtol=1e-6, atol=1e-6)
    angle = torch.nn.functional.cosine_similarity(x, y, dim=0).clamp(-1, 1).acos()
    assert pred["angle_deg"] == pytest.approx(math.degrees(angle.item()), abs=2e-5)
    stale = 0.5 * pred["decoded_norm"] / (1 + 0.1 * tau)
    assert x.norm().item() / stale == pytest.approx(pred["norm_over_stale"], rel=1e-6)


@pytest.mark.parametrize("aligned", [False, True])
def test_no_direction_effect_at_coverage_extremes(monkeypatch, aligned):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from protocol_checks import geometry

    q = torch.tensor([[1.0], [0.0]])
    history = {0: (q, torch.ones(1))}
    row = q.T if aligned else q.flip(0).T
    result = geometry({0: (torch.ones(1, 1), row)}, history, 3)
    assert result["coverage"] == float(aligned)
    assert result["angle_deg"] == pytest.approx(0.0, abs=2e-6)
    assert result["norm_over_stale"] == pytest.approx(1.0 if aligned else 1.3**0.7)
