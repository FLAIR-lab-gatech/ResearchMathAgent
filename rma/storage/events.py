"""Event record yielded by the LLM-backed concept/literature generators."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentEvent:
    type: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"type": self.type, **self.data}
