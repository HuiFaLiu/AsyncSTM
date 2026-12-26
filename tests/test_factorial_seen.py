"""CPU-only controls for the fixed-state decoding study."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

spec = importlib.util.spec_from_file_location(
    "factorial_seen", Path(__file__).parents[1] / "scripts/factorial_seen.py"
)
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


def test_design():
    names = {fs.name(p, a, s) for p in fs.CUTS for a, s in fs.CELLS}
    assert len(names) == 16
    assert fs.THINK_RULES != fs.constrained.RULES
    assert "No explanation" not in fs.THINK_RULES
    with pytest.raises(ValueError):
        fs.name(0, "A", 0)
    with pytest.raises(ValueError):
        fs.name(100, "A", 42)


def test_legal_sampling():
    scores = torch.tensor([0.0, 0.0, -torch.log(torch.tensor(2.0)) * 0.4])
    assert fs.choose(scores, [7, 9, 14]) == 7
    assert [fs.choose(scores, [7, 9, 14], u) for u in (0.39, 0.41, 0.79, 0.81)] == [7, 9, 9, 14]
    with pytest.raises(ValueError):
        fs.choose(torch.tensor([float("nan")]), [1])


@torch.inference_mode()
def test_prefix_batch_with_gaps_and_reordered_rows():
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=48,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=48,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg).eval()
    engine = fs.PrefixBatch(model)

    def check(logits, prompts):
        for output, p in zip(logits, prompts):
            expected = model(torch.tensor([p])).logits[0, -1]
            torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)

    prompts = [[1, 2, 3], [9] * 280, [6, 2, 3, 5, 4]]
    logits, lengths = engine.prefill(list("abc"), prompts)
    assert lengths == [0, 0, 0]
    check(logits, prompts)
    engine.advance([[1], [], [7]])
    logits = engine.advance([[9], [9], [9]])
    check(logits, [prompts[0] + [1, 9], prompts[1] + [9], prompts[2] + [7, 9]])
    new = [[6, 2, 3, 6], [1, 2, 3, 5, 6, 7]]
    logits, lengths = engine.prefill(list("ca"), new)
    assert lengths == [3, 3]
    check(logits, new)
    other = [[1, 6, 9], [6, 2, 3, 6, 7, 8]]
    logits, lengths = engine.prefill(list("ac"), other)
    assert lengths == [1, 4]
    check(logits, other)


class Tokenizer:
    eos_token_id = 6
    pad_token_id = 0

    def __call__(self, menu, **kwargs):
        return SimpleNamespace(input_ids=[[int(x) for x in m] for m in menu])

    def decode(self, ids):
        return "".join(str(i) for i in ids)

    def encode(self, *args, **kwargs):
        return [4]


class Engine:
    def prefill(self, keys, prompts):
        return self.advance(prompts), [0, 0]

    def advance(self, feed):
        return torch.tensor(
            [[0.0, 1.0, 5.0, 3.0, 4.0, 10.0, 6.0], [0.0, 3.0, 2.0, 1.0, 0.0, 2.0, 10.0]]
        )


@pytest.mark.parametrize("sample", [False, True])
def test_decode_budget_prefix_commands_and_eos(sample):
    args = Engine(), Tokenizer(), ["a", "b"], [[1], [2]], [["12", "13"], ["3", "32"]]
    no = fs.decode(*args, False, sample, 42, 1)
    yes = fs.decode(*args, True, sample, 42, 1)
    assert [r["action"] for r in yes] == [r["action"] for r in no] == ["12", "3"]
    assert [r["think_tokens"] for r in yes] == [64, 0]
    assert [r["think_stop"] for r in yes] == ["cap", "eos"]
    assert all(r["think_tokens"] == 0 for r in no)


def test_invalid_record():
    row = dict(game="a", split="valid_seen")
    step = dict(
        action="1",
        menu=["2"],
        reused=0,
        prefix_tokens=1,
        think_tokens=0,
        think_chars=0,
        think_stop="off",
        action_tokens=1,
    )
    rec = dict(**row, id="A", success=True, reason="won", trace=[step], **fs.metrics([step]))
    with pytest.raises(ValueError, match="illegal"):
        fs.audit_record(rec, row, "A")
    step["menu"] = ["1"]
    fs.audit_record(rec, row, "A")
    with pytest.raises(ValueError):
        fs.audit_record(rec, dict(row, split="valid_unseen"), "A")
