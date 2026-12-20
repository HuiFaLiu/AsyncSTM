from __future__ import annotations

from typing import List, Tuple

from .agn_ttt import ShortTermMemoryWindow


class ShortTermMemoryExtractor:
    """Compatibility interface over the six-record FAST memory window."""

    def __init__(self, window_size: int = 6, llm=None):
        self.window_size = window_size
        self.llm = llm
        self.memory = ShortTermMemoryWindow(window_size=window_size)

    def add_observation(
        self,
        observation: str,
        action: str,
        reflection: str = "",
    ) -> None:
        self.memory.add(observation, action, reflection)

    def get_raw_window(self) -> List[Tuple[str, str, str]]:
        return [
            (record.observation, record.action, record.reflection)
            for record in self.memory.records()
        ]

    def get_window_text(self) -> str:
        return self.memory.serialize(include_reflection=True)

    def get_summary(self) -> str:
        window_text = self.get_window_text()
        if not window_text:
            return ""
        if self.llm is None:
            return window_text
        prompt = (
            "Compress these recent interactions into a concise short-term memory. "
            "Preserve observations, actions, reflections, and environment changes.\n\n"
            f"{window_text}\n\nShort-term memory:"
        )
        try:
            return self.llm.generate(
                prompt,
                max_new_tokens=256,
                temperature=0.0,
            ).strip()
        except Exception:
            return window_text

    def get_encoding_summary(self) -> str:
        return self.get_window_text()

    def get_memory_summary_xi(self) -> str:
        return self.get_window_text()

    def clear(self) -> None:
        self.memory.clear()

    def __len__(self) -> int:
        return len(self.memory)
