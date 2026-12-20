from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, Optional, Tuple

from packaging.version import Version

from async_stm.core.io import (
    PROJECT_ROOT,
    evaluation_log_root,
    evaluation_result_root,
    training_log_root,
)


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    display_name: str
    huggingface_id: str
    checkpoint_dir: str
    lora_slug: str
    attention_implementation: str = "sdpa"
    disable_sliding_window: bool = False

    @property
    def checkpoint_path(self) -> Path:
        return PROJECT_ROOT / "checkpoints" / self.checkpoint_dir

    def lora_pool_path(self, benchmark: str) -> Path:
        return PROJECT_ROOT / "long_term_lora_pools" / f"{benchmark}_{self.lora_slug}"

    def log_path(self, benchmark: str) -> Path:
        return evaluation_log_root(benchmark, self.key)

    def result_path(self, benchmark: str) -> Path:
        return evaluation_result_root(benchmark, self.key)

    def training_log_path(self, benchmark: str) -> Path:
        return training_log_root(benchmark, self.key)

    def model_load_kwargs(self) -> Dict[str, object]:
        kwargs: Dict[str, object] = {
            "attn_implementation": self.attention_implementation,
        }
        if self.disable_sliding_window:
            kwargs["sliding_window"] = None
        return kwargs


BACKBONES: Dict[str, BackboneSpec] = {
    "qwen3_1_7b": BackboneSpec(
        key="qwen3_1_7b",
        display_name="Qwen3-1.7B",
        huggingface_id="Qwen/Qwen3-1.7B",
        checkpoint_dir="qwen3_1_7b",
        lora_slug="qwen3_1_7b",
    ),
    "llama3_8b": BackboneSpec(
        key="llama3_8b",
        display_name="Llama3-8B",
        huggingface_id="meta-llama/Meta-Llama-3-8B-Instruct",
        checkpoint_dir="llama3_8b_instruct",
        lora_slug="llama3_8b",
    ),
    "qwen3_8b": BackboneSpec(
        key="qwen3_8b",
        display_name="Qwen3-8B",
        huggingface_id="Qwen/Qwen3-8B",
        checkpoint_dir="qwen3_8b",
        lora_slug="qwen3_8b",
    ),
    "qwen2_5_7b": BackboneSpec(
        key="qwen2_5_7b",
        display_name="Qwen2.5-7B-Instruct",
        huggingface_id="Qwen/Qwen2.5-7B-Instruct",
        checkpoint_dir="qwen2_5_7b_instruct",
        lora_slug="qwen2_5",
        disable_sliding_window=True,
    ),
}

ALIASES = {
    "qwen3-1.7b": "qwen3_1_7b",
    "llama3-8b": "llama3_8b",
    "qwen3-8b": "qwen3_8b",
    "qwen2.5-7b": "qwen2_5_7b",
    "qwen2.5-7b-instruct": "qwen2_5_7b",
}


def backbone_choices() -> Tuple[str, ...]:
    return tuple(BACKBONES)


def get_backbone(name: str) -> BackboneSpec:
    key = ALIASES.get(name.lower(), name.lower())
    try:
        return BACKBONES[key]
    except KeyError as exc:
        choices = ", ".join(backbone_choices())
        raise ValueError(f"Unknown backbone {name!r}; choose one of: {choices}") from exc


def chat_template_kwargs(name: str) -> Dict[str, bool]:
    backbone = get_backbone(name)
    return {"enable_thinking": False} if backbone.key.startswith("qwen3_") else {}


def validate_backbone_runtime(
    name: str,
    *,
    python_version: Optional[Tuple[int, int]] = None,
    transformers_version: Optional[str] = None,
) -> None:
    backbone = get_backbone(name)
    if not backbone.key.startswith("qwen3_"):
        return

    active_python = python_version or sys.version_info[:2]
    if active_python < (3, 9):
        raise RuntimeError(
            f"{backbone.display_name} requires Python 3.9 or newer because its "
            "Transformers implementation starts at version 4.51."
        )

    if transformers_version is None:
        try:
            transformers_version = version("transformers")
        except PackageNotFoundError as exc:
            raise RuntimeError("Transformers is required to load a Qwen3 backbone.") from exc
    if Version(transformers_version) < Version("4.51.0"):
        raise RuntimeError(
            f"{backbone.display_name} requires transformers>=4.51.0; "
            f"found {transformers_version}."
        )
