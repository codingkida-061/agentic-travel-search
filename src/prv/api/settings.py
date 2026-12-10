"""The assistant server's settings, from the environment (container-friendly); command-line flags override."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    mode: str = "portal"                # portal: signed-in B2B Portal agents; demo: recorded fares, this machine
    portal_url: str | None = None       # gt-portal-backend base URL, e.g. http://portal-backend:8000
    data_dir: Path = Path("data")       # holds interim/offers.db (and the estimator's sample cache)
    host: str = "127.0.0.1"
    port: int = 8703
    rate_limit: int = 20                # questions per agent per minute
    query_log_dir: Path | None = None   # where the scrubbed query log goes; off without a salt
    query_log_salt: str | None = None
    use_llm: bool = True                # demo mode only: fare-rule answers with the local model
    redis_url: str | None = None        # shared limits and conversations, so several copies can run
    max_chats: int = 24                 # chats one copy answers at once; past it agents hear "busy"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        log_dir = env.get("PRV_QUERY_LOG_DIR")
        return cls(mode=env.get("PRV_MODE", "portal"), portal_url=env.get("PRV_PORTAL_URL") or None,
                   data_dir=Path(env.get("PRV_DATA_DIR", "data")), host=env.get("PRV_HOST", "127.0.0.1"),
                   port=int(env.get("PRV_PORT", "8703")), rate_limit=int(env.get("PRV_RATE_LIMIT", "20")),
                   query_log_dir=Path(log_dir) if log_dir else None,
                   query_log_salt=env.get("PRV_QUERY_LOG_SALT") or None,
                   redis_url=env.get("PRV_REDIS_URL") or None, max_chats=int(env.get("PRV_MAX_CHATS", "24")))
