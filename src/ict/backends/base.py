from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class RawChoice:
    """One answer to a pairwise question, in presented order."""

    choice: str | None          # "A", "B", "neither", or None if unparseable / failed
    stop_reason: str | None = None
    error: str | None = None
    raw_text: str | None = None
    served_by: str | None = None  # who actually answered (model snapshot / hosting provider)


class ChatBackend(Protocol):
    """Anything that can answer one pairwise question. Must be safe to call from threads."""

    model: str

    def choose(self, system: str | None, user: str) -> RawChoice: ...
