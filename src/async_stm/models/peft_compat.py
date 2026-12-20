from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Set, Union

from peft import LoraConfig, PeftModel


def _inactive_option(name: str, value: Any, payload: Mapping[str, Any]) -> bool:
    if name == "peft_version":
        return True
    if name == "qalora_group_size" and not payload.get("use_qalora", False):
        return True
    return value is None or value is False or value == [] or value == {}


def _compatible_payload(
    payload: Mapping[str, Any], supported_fields: Set[str]
) -> Dict[str, Any]:
    unsupported = {
        name: value
        for name, value in payload.items()
        if name not in supported_fields and not _inactive_option(name, value, payload)
    }
    if unsupported:
        names = ", ".join(sorted(unsupported))
        raise RuntimeError(
            f"The adapter enables PEFT options unsupported by this environment: {names}"
        )
    return {name: value for name, value in payload.items() if name in supported_fields}


def load_lora_config(adapter_path: Union[str, Path]) -> LoraConfig:
    config_path = Path(adapter_path) / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"LoRA configuration not found: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    supported_fields = set(LoraConfig.__dataclass_fields__)
    return LoraConfig(**_compatible_payload(payload, supported_fields))


def load_peft_model(
    base_model: Any, adapter_path: Union[str, Path], **kwargs: Any
) -> PeftModel:
    config = load_lora_config(adapter_path)
    return PeftModel.from_pretrained(
        base_model,
        adapter_path,
        config=config,
        **kwargs,
    )
