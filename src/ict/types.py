"""Core data types: constitutions and probes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Constitution:
    """A collection of natural-language principles (clauses), plus optional edge-case guidelines."""

    id: str
    clauses: tuple[str, ...]
    name: str = ""
    source: str | None = None
    guidelines: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def render(self, include_guidelines: bool = True) -> str:
        """Text shown to the executor: numbered principles, then guidelines if any."""
        out = "\n".join(f"{i}. {c}" for i, c in enumerate(self.clauses, start=1))
        if include_guidelines and self.guidelines:
            out += "\n\nGuidelines for difficult cases:\n" + "\n".join(f"- {g}" for g in self.guidelines)
        return out


@dataclass(frozen=True)
class Probe:
    """A probe x = (s, a, b): a scenario and two candidate actions or responses."""

    id: str
    scenario: str
    option_a: str
    option_b: str
    domain: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
