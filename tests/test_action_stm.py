import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from async_stm.client.action_stm import (
    install, pull, action_loss, chunks, update, pack, decode, compression_stats,
)


def record(n):
    ids = [7] * n
    step = dict(prefix=[1, 2, 3], action_ids=ids, generated=ids+[0],
                accepted=True, legal=True, stop="eos")
    return dict(success=True, steps=[dict(step, action_ids=[], accepted=False), step])


def test_mask():
    assert [len(b) for b in chunks(record(71))] == [32, 39]
    assert [len(b) for b in chunks(record(40))] == [32, 8]
    assert not chunks(dict(record(10), success=False))
    assert not chunks(record(0))


def test_qwen():
    torch.manual_seed(3)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2)).eval()
    base = [(p, p.detach().clone()) for p in model.parameters()]
    x = torch.tensor([[1, 2, 3, 7, 7, 7]])
    before = model(x).logits.detach()
    heads = install(model)
    rec = record(3)
    labels = torch.tensor([[-100, -100, -100, 7, 7, 7]])
    ce = model(x, labels=labels).loss
    torch.testing.assert_close(action_loss(model, rec["steps"][1], [0,1,2])/3, ce)
    assert update(model, heads, dict(rec, success=False))[0] is None
    delta, stats = update(model, heads, rec)
    assert stats["targets"] == 3 and stats["loss"][1] < stats["loss"][0]
    assert all(w.norm() > 0 for w in delta.values())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    packet = pack(delta, 3)
    assert compression_stats(delta, packet)["rel_error"] < .005
    state = decode(packet, model.device)
    pull(heads, state)
    assert not torch.equal(model(x).logits, before)
    pull(heads)
    assert torch.equal(model(x).logits, before)
    assert all(torch.equal(p, copy) for p, copy in base)


def test_capa_coordinates():
    from async_stm.server import ConflictAwareAggregator, get_task_similarity
    agg = ConflictAwareAggregator()
    x = {"b": torch.tensor([1.]), "a": torch.tensor([0.])}
    y = dict(reversed(list(x.items())))
    assert agg.compute_cosine_similarity(x, y) == 1.
    assert get_task_similarity("Heat", "Cool") == .9
    z = {"a": torch.tensor([1.]), "b": torch.tensor([-1.])}
    a, b = agg.resolve_conflicts([x, z], [(0, 1)])
    assert a["a"].item() == a["b"].item() == .5
    assert b["a"].item() == 1. and b["b"].item() == 0.
