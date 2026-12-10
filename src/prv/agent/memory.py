"""Where the travel agent keeps each conversation between questions: the recent messages, and the figures
the tools have returned (a follow-up may repeat them).

`InMemory` is for one copy of the assistant. `RedisMemory` lets several copies share the load: a follow-up
can reach a different copy than the question before it. Redis keys are a hash of the conversation id, and
conversations expire after `ttl_s` without a question. If Redis is down the agent answers without history
rather than failing, and Redis is not tried again for half a minute.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from typing import Protocol

from redis.exceptions import RedisError

from prv.breaker import Breaker

Conversation = tuple[list[dict], set[int]]


class Memory(Protocol):
    def load(self, conversation: str) -> Conversation: ...

    def save(self, conversation: str, history: list[dict], known: set[int]) -> None: ...


class InMemory:
    def __init__(self, max_conversations: int = 500) -> None:
        self.max_conversations = max_conversations
        self._saved: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def load(self, conversation: str) -> Conversation:
        with self._lock:
            history, known = self._saved.get(conversation, ([], set()))
            return list(history), set(known)

    def save(self, conversation: str, history: list[dict], known: set[int]) -> None:
        with self._lock:
            self._saved.pop(conversation, None)  # re-inserted last: the dict keeps the most recent at the end
            self._saved[conversation] = (list(history), set(known))
            while len(self._saved) > self.max_conversations:
                self._saved.pop(next(iter(self._saved)))


class RedisMemory:
    def __init__(self, client, ttl_s: int = 2 * 3600, prefix: str = "prv:conversation:",
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.client, self.ttl_s, self.prefix = client, ttl_s, prefix
        self.breaker = Breaker("conversation memory (Redis)", clock=clock)

    def key(self, conversation: str) -> str:
        return self.prefix + hashlib.sha256(conversation.encode()).hexdigest()[:32]

    def load(self, conversation: str) -> Conversation:
        if not self.breaker.closed():
            return [], set()
        try:
            raw = self.client.get(self.key(conversation))
        except RedisError as error:
            self.breaker.failed(error)
            return [], set()
        if not raw:
            return [], set()
        saved = json.loads(raw)
        return saved["history"], set(saved["known"])

    def save(self, conversation: str, history: list[dict], known: set[int]) -> None:
        if not self.breaker.closed():
            return
        value = json.dumps({"history": history, "known": sorted(known)}, ensure_ascii=False)
        try:
            self.client.set(self.key(conversation), value, ex=self.ttl_s)
        except RedisError as error:
            self.breaker.failed(error)
