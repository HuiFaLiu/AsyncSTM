from contextlib import contextmanager
from typing import Iterator


@contextmanager
def without_lora_adapters(model) -> Iterator[None]:
    disable_adapter = getattr(model, "disable_adapter", None)
    if callable(disable_adapter):
        with disable_adapter():
            yield
        return

    if getattr(model, "peft_config", None):
        raise RuntimeError("The PEFT model does not support temporarily disabling adapters")
    yield
