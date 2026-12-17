"""The local chat model every LLM role uses, plus a disk cache so long runs can resume.

One model for all systems keeps the comparison fair: Qwen2.5-1.5B-Instruct (4-bit GGUF, the planner's
base model in the design) through llama.cpp on the CPU, temperature 0 and a fixed seed. The GGUF file is
downloaded once from the Qwen repository into `PRV_MODEL_DIR` (default `data/models`, git-ignored).

`CachedChat` stores every reply keyed by (model, messages, parameters) in a JSONL file, with the tokens
and seconds the original call cost, so a rerun replays the same replies and still reports the true cost.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from prv.rules.dense import model_dir

QWEN_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
QWEN_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"


@dataclass
class ChatStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cache_hits: int = 0

    def add(self, prompt_tokens: int, completion_tokens: int, seconds: float) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.seconds += seconds

    def snapshot(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 3)}


class ChatModel(Protocol):
    name: str
    stats: ChatStats

    def chat(self, messages: list[dict], max_tokens: int = 256, json_schema: dict | None = None,
             stop: list[str] | None = None) -> str: ...


def parse_json(text: str) -> dict | None:
    """The first balanced {...} object in a reply, or None. Tolerates chatter and code fences."""
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for end in range(start, len(text)):
            ch = text[end]
            if in_string:
                escaped = not escaped and ch == "\\"
                if ch == '"' and not escaped:
                    in_string = False
                if ch != "\\":
                    escaped = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:end + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


class LlamaCppChat:
    def __init__(self, repo: str = QWEN_REPO, filename: str = QWEN_FILE, n_ctx: int = 8192, n_threads: int = 4,
                 seed: int = 0, cache_dir: Path | None = None, model_path: Path | None = None) -> None:
        """`model_path` opens a local GGUF file (a fine-tuned model) instead of downloading `repo`/`filename`."""
        from llama_cpp import Llama

        if model_path is not None:
            path = str(model_path)
            self.name = Path(model_path).name
        else:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo, filename, cache_dir=str(cache_dir or model_dir()))
            self.name = f"{repo}/{filename}"
        self.model = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads, n_batch=512, seed=seed,
                           verbose=False)
        self.stats = ChatStats()

    def chat(self, messages: list[dict], max_tokens: int = 256, json_schema: dict | None = None,
             stop: list[str] | None = None) -> str:
        started = time.perf_counter()
        kwargs = {"messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stop": stop or None}
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": json_schema}
        out = self.model.create_chat_completion(**kwargs)
        usage = out.get("usage") or {}
        self.stats.add(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                       time.perf_counter() - started)
        return out["choices"][0]["message"]["content"] or ""


class CachedChat:
    def __init__(self, inner: ChatModel, path: Path | str, model_key: str | None = None) -> None:
        self.inner = inner
        self.name = inner.name
        self.model_key = model_key or inner.name
        self.path = Path(path)
        self.stats = ChatStats()
        self._cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._cache[entry["key"]] = entry

    def _key(self, messages, max_tokens, json_schema, stop) -> str:
        payload = json.dumps([self.model_key, messages, max_tokens, json_schema, stop], sort_keys=True,
                             ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], max_tokens: int = 256, json_schema: dict | None = None,
             stop: list[str] | None = None) -> str:
        key = self._key(messages, max_tokens, json_schema, stop)
        if key in self._cache:
            entry = self._cache[key]
            self.stats.add(entry["prompt_tokens"], entry["completion_tokens"], entry["seconds"])
            self.stats.cache_hits += 1
            return entry["reply"]
        before = self.inner.stats.snapshot()
        reply = self.inner.chat(messages, max_tokens=max_tokens, json_schema=json_schema, stop=stop)
        after = self.inner.stats.snapshot()
        entry = {"key": key, "reply": reply,
                 "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
                 "completion_tokens": after["completion_tokens"] - before["completion_tokens"],
                 "seconds": round(after["seconds"] - before["seconds"], 3)}
        self._cache[key] = entry
        self.stats.add(entry["prompt_tokens"], entry["completion_tokens"], entry["seconds"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return reply
