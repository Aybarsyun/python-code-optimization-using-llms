from __future__ import annotations

import time
from collections.abc import Callable

from llmopt.errors import BudgetExceeded


class Deadline:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.started = clock()
        self.ends = self.started + seconds

    @property
    def elapsed(self) -> float:
        return max(0.0, self.clock() - self.started)

    def remaining(self, cap: float | None = None) -> float:
        remaining = self.ends - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("Run time budget exhausted; no unvalidated patch will be accepted.")
        return min(remaining, cap) if cap is not None else remaining
