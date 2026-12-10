"""After a failed call to a shared store (Redis), leave it alone for a while: each try against a store that is
down costs seconds, and every chat would pay them."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

logger = logging.getLogger("prv.breaker")


class Breaker:
    def __init__(self, name: str, pause_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.name, self.pause_s, self.clock = name, pause_s, clock
        self._down_until = 0.0
        self._lock = threading.Lock()

    def closed(self) -> bool:
        """True when the store may be tried."""
        return self.clock() >= self._down_until

    def failed(self, error: Exception) -> None:
        with self._lock:
            first = self.closed()
            self._down_until = self.clock() + self.pause_s
        if first:
            logger.warning("%s unavailable (%s); not tried for %.0f s", self.name, type(error).__name__,
                           self.pause_s)
