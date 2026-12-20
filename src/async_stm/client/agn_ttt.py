from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class InteractionRecord:
    observation: str
    action: str
    reflection: str


@dataclass(frozen=True)
class AGNTTTResult:
    delta_norm: float
    mean_chunk_grad_norm: float
    num_chunks: int
    local_epochs: int
    parameters: Optional[Dict[str, torch.Tensor]] = None


class ShortTermMemoryWindow:
    def __init__(self, window_size: int = 6):
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window_size = window_size
        self._records: Deque[InteractionRecord] = deque(maxlen=window_size)

    def add(self, observation: str, action: str, reflection: str) -> None:
        self._records.append(
            InteractionRecord(
                observation=(observation or "").strip(),
                action=(action or "").strip(),
                reflection=(reflection or "").strip(),
            )
        )

    def records(self) -> List[InteractionRecord]:
        return list(self._records)

    def serialize(self, include_reflection: bool = True) -> str:
        entries = []
        for index, record in enumerate(self._records, start=1):
            entry = [
                f"Step {index}",
                f"Observation: {record.observation}",
                f"Action: {record.action}",
            ]
            if include_reflection:
                entry.append(f"Reflection: {record.reflection}")
            entries.append("\n".join(entry))
        return "\n\n".join(entries)

    def clear(self) -> None:
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)


def derive_reflection(
    previous_observation: str,
    action: str,
    next_observation: str,
    *,
    succeeded: bool = False,
) -> str:
    previous = (previous_observation or "").strip()
    current = (next_observation or "").strip()
    lowered = current.lower()
    failure_markers = (
        "nothing happens",
        "you can't",
        "there is no",
        "invalid action",
        "not available",
    )
    if succeeded:
        return "The action completed the task; retain this transition as a successful strategy."
    if any(marker in lowered for marker in failure_markers):
        return "The action failed or produced invalid feedback; avoid repeating it without new evidence."
    if current == previous:
        return "The observation did not change; choose an action that produces new information."
    return (
        f"The environment changed after '{action}'; use the new observation for the next decision."
    )


def average_normalized_gradients(
    chunk_gradients: Sequence[Dict[str, torch.Tensor]], epsilon: float = 1e-8
) -> Tuple[Dict[str, torch.Tensor], float]:
    if not chunk_gradients:
        return {}, 0.0
    keys = tuple(chunk_gradients[0])
    if any(tuple(gradients) != keys for gradients in chunk_gradients):
        raise ValueError("All chunk gradients must have identical parameter keys")

    norms = []
    for gradients in chunk_gradients:
        norm_sq = sum(
            torch.sum(gradient.detach().float() ** 2).item() for gradient in gradients.values()
        )
        norms.append(math.sqrt(norm_sq))
    mean_norm = sum(norms) / len(norms)

    averaged = {}
    for key in keys:
        accumulator = torch.zeros_like(chunk_gradients[0][key], dtype=torch.float32)
        for gradients, norm in zip(chunk_gradients, norms):
            accumulator.add_(gradients[key].detach().float(), alpha=mean_norm / (norm + epsilon))
        averaged[key] = accumulator / len(chunk_gradients)
    return averaged, mean_norm


def get_transformer_layers(model):
    candidates = (
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "layers"),
        ("model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
    )
    for path in candidates:
        current = model
        for attribute in path:
            if not hasattr(current, attribute):
                break
            current = getattr(current, attribute)
        else:
            return current
    raise RuntimeError("Unable to locate transformer layers")


def get_model_input_device(model) -> torch.device:
    if hasattr(model, "hf_device_map"):
        for key in (
            "model.embed_tokens",
            "base_model.model.model.embed_tokens",
            "base_model.model.embed_tokens",
        ):
            device = model.hf_device_map.get(key)
            if device is not None and device not in {"cpu", "disk"}:
                return torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    return next(model.parameters()).device


def compress_short_term_memory(
    model,
    tokenizer,
    memory: ShortTermMemoryWindow,
    *,
    include_reflection: bool = True,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 256,
    max_chars: int = 6500,
    chat_template_kwargs: Optional[Mapping[str, object]] = None,
) -> str:
    raw_memory = memory.serialize(include_reflection=include_reflection)
    if not raw_memory:
        return ""
    prompt = (
        "Compress the recent agent interactions into a concise short-term memory. "
        "Preserve current state, useful object or product facts, failed actions, "
        "environment changes, and the next-action implications. Do not invent facts.\n\n"
        f"{raw_memory}\n\nShort-term memory:"
    )
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "You compress task-specific interaction memory.",
                    },
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
                **dict(chat_template_kwargs or {}),
            )
        except (TypeError, ValueError):
            pass

    device = get_model_input_device(model)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max(2, max_input_tokens - max_new_tokens),
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    input_length = inputs["input_ids"].shape[1]
    was_training = model.training
    model.eval()
    try:
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_k": None,
            "top_p": None,
        }
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            generation_kwargs["pad_token_id"] = eos_token_id
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                **generation_kwargs,
            )
        summary = tokenizer.decode(output_ids[0, input_length:], skip_special_tokens=True).strip()
    finally:
        model.train(was_training)
    return (summary or raw_memory)[:max_chars]


class AGNTTTUpdater:
    def __init__(
        self,
        *,
        learning_rate: float = 1e-5,
        chunk_size: int = 128,
        local_epochs: int = 10,
        last_n_layers: int = 2,
        gradient_clip: float = 1.0,
        update_norm_cap: float = 1.0,
        max_input_tokens: int = 4096,
        normalize_chunks: bool = True,
        epsilon: float = 1e-8,
    ):
        if chunk_size < 2:
            raise ValueError("chunk_size must be at least 2")
        if local_epochs < 1:
            raise ValueError("local_epochs must be at least 1")
        if last_n_layers < 1:
            raise ValueError("last_n_layers must be at least 1")
        self.learning_rate = learning_rate
        self.chunk_size = chunk_size
        self.local_epochs = local_epochs
        self.last_n_layers = last_n_layers
        self.gradient_clip = gradient_clip
        self.update_norm_cap = update_norm_cap
        self.max_input_tokens = max_input_tokens
        self.normalize_chunks = normalize_chunks
        self.epsilon = epsilon

    def target_parameters(self, model) -> Dict[str, torch.nn.Parameter]:
        layers = get_transformer_layers(model)
        start = max(0, len(layers) - self.last_n_layers)
        return {
            f"layer_{index}_down_proj": layers[index].mlp.down_proj.weight
            for index in range(start, len(layers))
        }

    def _tokenize(self, tokenizer, text: str, device: torch.device) -> torch.Tensor:
        tokenized = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
            add_special_tokens=True,
        )
        return tokenized["input_ids"].to(device)

    def _split_token_ids(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        return [
            input_ids[:, start : start + self.chunk_size]
            for start in range(0, input_ids.shape[1], self.chunk_size)
            if input_ids[:, start : start + self.chunk_size].shape[1] > 1
        ]

    def _chunk_gradients(
        self,
        model,
        parameters: Dict[str, torch.nn.Parameter],
        input_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        outputs = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=input_ids,
        )
        gradients = torch.autograd.grad(
            outputs.loss,
            tuple(parameters.values()),
            allow_unused=True,
        )
        return {
            key: (
                gradient
                if gradient is not None
                else torch.zeros_like(parameter, memory_format=torch.preserve_format)
            )
            for (key, parameter), gradient in zip(parameters.items(), gradients)
        }

    @staticmethod
    def _global_norm(tensors: Iterable[torch.Tensor]) -> float:
        norm_sq = sum(torch.sum(tensor.detach().float() ** 2).item() for tensor in tensors)
        return math.sqrt(norm_sq)

    def update(
        self,
        model,
        tokenizer,
        memory_text: str,
        *,
        master_parameters: Optional[Dict[str, torch.Tensor]] = None,
    ) -> AGNTTTResult:
        if not memory_text.strip():
            return AGNTTTResult(0.0, 0.0, 0, self.local_epochs)

        input_device = get_model_input_device(model)
        input_ids = self._tokenize(tokenizer, memory_text, input_device)
        return self.update_token_ids(
            model,
            input_ids,
            master_parameters=master_parameters,
        )

    def update_token_ids(
        self,
        model,
        input_ids: torch.Tensor,
        *,
        master_parameters: Optional[Dict[str, torch.Tensor]] = None,
    ) -> AGNTTTResult:
        input_device = get_model_input_device(model)
        chunks = self._split_token_ids(input_ids.to(input_device))
        if not chunks:
            return AGNTTTResult(0.0, 0.0, 0, self.local_epochs)

        parameters = self.target_parameters(model)
        original_requires_grad = {
            name: parameter.requires_grad for name, parameter in model.named_parameters()
        }
        if master_parameters is not None and set(master_parameters) != set(parameters):
            raise ValueError("master_parameters must match the selected down_proj matrices")
        initial = {}
        for key, parameter in parameters.items():
            source = master_parameters[key] if master_parameters is not None else parameter.detach()
            initial[key] = source.to(device=parameter.device, dtype=torch.float32).clone()
        master_parameters = {key: value.clone() for key, value in initial.items()}
        was_training = model.training
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in parameters.values():
            parameter.requires_grad = True

        epoch_mean_norms = []
        model.eval()
        try:
            for _ in range(self.local_epochs):
                chunk_norms = []
                for chunk in chunks:
                    gradients = self._chunk_gradients(model, parameters, chunk)
                    chunk_norms.append(self._global_norm(gradients.values()))
                    del gradients
                mean_norm = sum(chunk_norms) / len(chunk_norms)
                epoch_mean_norms.append(mean_norm)

                accumulated = {
                    key: torch.zeros_like(parameter, dtype=torch.float32)
                    for key, parameter in parameters.items()
                }
                for chunk, chunk_norm in zip(chunks, chunk_norms):
                    gradients = self._chunk_gradients(model, parameters, chunk)
                    scale = (
                        mean_norm / (chunk_norm + self.epsilon) if self.normalize_chunks else 1.0
                    )
                    for key, gradient in gradients.items():
                        accumulated[key].add_(gradient.detach().float(), alpha=scale)
                    del gradients

                for gradient in accumulated.values():
                    gradient.div_(len(chunks))
                aggregate_norm = self._global_norm(accumulated.values())
                clip_scale = min(
                    1.0,
                    self.gradient_clip / (aggregate_norm + self.epsilon),
                )
                with torch.no_grad():
                    for key, parameter in parameters.items():
                        update = accumulated[key] * (-self.learning_rate * clip_scale)
                        master_parameters[key].add_(update)
                        parameter.copy_(master_parameters[key].to(dtype=parameter.dtype))
                model.zero_grad(set_to_none=True)

            delta_norm = self._global_norm(
                master_parameters[key] - initial[key] for key in parameters
            )
            if delta_norm > self.update_norm_cap:
                scale = self.update_norm_cap / (delta_norm + self.epsilon)
                with torch.no_grad():
                    for key, parameter in parameters.items():
                        master_parameters[key].sub_(initial[key]).mul_(scale).add_(initial[key])
                        parameter.copy_(master_parameters[key].to(dtype=parameter.dtype))
                delta_norm = self.update_norm_cap
        finally:
            model.zero_grad(set_to_none=True)
            for name, parameter in model.named_parameters():
                parameter.requires_grad = original_requires_grad[name]
            model.train(was_training)

        return AGNTTTResult(
            delta_norm=delta_norm,
            mean_chunk_grad_norm=sum(epoch_mean_norms) / len(epoch_mean_norms),
            num_chunks=len(chunks),
            local_epochs=self.local_epochs,
            parameters={
                key: value.detach().cpu().clone() for key, value in master_parameters.items()
            },
        )
