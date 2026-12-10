"""Limits that keep the assistant, the GPU and the suppliers safe under load.

- `RateLimiter`: questions per agent per sliding window, for one copy of the assistant.
- `RedisRateLimiter`: the same limit shared by every copy through Redis. If Redis is down, each copy
  counts on its own (an agent spread over n copies may get up to n times the limit) and Redis is not tried
  again for half a minute.
- `ChatGate`: how many chats one copy answers at once. Past it the agent gets "busy, try again" straight
  away instead of waiting in a queue that only grows.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable

from redis.exceptions import RedisError

from prv.breaker import Breaker


class RateLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._seen: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            seen = self._seen[key]
            while seen and now - seen[0] >= self.window_s:
                seen.popleft()
            if len(seen) >= self.limit:
                return False
            seen.append(now)
            return True


class RedisRateLimiter:
    """A sorted set per key holds the times of the questions let through in the window. Each question adds
    itself first and is taken out again if that puts the count over the limit, so two copies counting at
    the same moment can only refuse too often, never let too many through."""

    def __init__(self, client, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.time,
                 prefix: str = "prv:rate:") -> None:
        self.client, self.limit, self.window_s, self.clock, self.prefix = client, limit, window_s, clock, prefix
        self.breaker = Breaker("rate limit store (Redis)", clock=clock)
        self.local = RateLimiter(limit, window_s, clock)  # while Redis is down

    def allow(self, key: str) -> bool:
        if not self.breaker.closed():
            return self.local.allow(key)
        now, name = self.clock(), self.prefix + key
        member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"
        try:
            pipe = self.client.pipeline()
            pipe.zremrangebyscore(name, "-inf", now - self.window_s)
            pipe.zadd(name, {member: now})
            pipe.zcard(name)
            pipe.expire(name, int(self.window_s) + 1)
            count = pipe.execute()[2]
            if count > self.limit:
                self.client.zrem(name, member)
                return False
            return True
        except RedisError as error:
            self.breaker.failed(error)
            return self.local.allow(key)


class Permit:
    """A place in the gate; leaving more than once frees it once."""

    def __init__(self, gate: ChatGate) -> None:
        self._gate, self._left = gate, False
        self._lock = threading.Lock()

    def leave(self) -> None:
        with self._lock:
            if self._left:
                return
            self._left = True
        self._gate._release()


class ChatGate:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._free = threading.BoundedSemaphore(limit)
        self._lock = threading.Lock()
        self._in_use = 0

    @property
    def in_use(self) -> int:
        return self._in_use

    def enter(self) -> Permit | None:
        if not self._free.acquire(blocking=False):
            return None
        with self._lock:
            self._in_use += 1
        return Permit(self)

    def _release(self) -> None:
        with self._lock:
            self._in_use -= 1
        self._free.release()
