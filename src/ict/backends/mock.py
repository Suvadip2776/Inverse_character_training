"""Backend driven by a Python function, for tests and dry runs."""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np

from ict.backends.base import RawChoice


class FunctionBackend:
    """Answers "A" with probability prob_first(system, user), otherwise "B"."""

    def __init__(self, prob_first: Callable[[str | None, str], float], model: str = "mock", seed: int = 0):
        self.model = model
        self._f = prob_first
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def choose(self, system: str | None, user: str) -> RawChoice:
        p = self._f(system, user)
        with self._lock:
            u = self._rng.random()
        return RawChoice(choice="A" if u < p else "B", stop_reason="end_turn")
