"""The agent's LLM on a remote GPU, behind an OpenAI-compatible URL.

The model (Qwen2.5-7B-Instruct, 4-bit) is served by vLLM on a free Colab or Kaggle GPU and reached through a
Cloudflare tunnel (notebooks/serve_llm_colab.ipynb prints the URL and key). Nothing here is specific to
Colab: any OpenAI-compatible endpoint works, so going live means changing three settings:

    PRV_LLM_URL    https://<name>.trycloudflare.com/v1
    PRV_LLM_KEY    the key the notebook printed
    PRV_LLM_MODEL  Qwen/Qwen2.5-7B-Instruct-AWQ (the default)

A free GPU session stops after some hours. Every failure to get a model reply (timeout, refused, an error
page from the tunnel) is `LLMUnavailable`, and `available()` is a cheap cached check, so the agent can fall
back to its rule-based reader and say so. The key and the messages are never logged.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import httpx

from prv.llm.chat import ChatStats

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
TIMEOUT_S = 60.0
AVAILABLE_CACHE_S = 30.0


class LLMUnavailable(Exception):
    """The remote model did not answer (the GPU session is off, or the tunnel is down)."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = ""  # as the model wrote them, for the error it is shown when they were unreadable


@dataclass
class Message:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


def _tool_call(raw: dict) -> ToolCall:
    function = raw.get("function") or {}
    text = function.get("arguments") or ""
    try:
        arguments = json.loads(text) if text else {}
    except json.JSONDecodeError:
        arguments = {}
    return ToolCall(id=str(raw.get("id") or ""), name=str(function.get("name") or ""),
                    arguments=arguments if isinstance(arguments, dict) else {}, raw_arguments=text)


class RemoteChat:
    def __init__(self, base_url: str, api_key: str, model: str = DEFAULT_MODEL, timeout: float = TIMEOUT_S,
                 transport: httpx.BaseTransport | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.base_url, self.name = base_url.rstrip("/"), model
        self.stats = ChatStats()
        self._clock = clock
        self._checked: tuple[float, bool] | None = None
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport,
                                  headers={"Authorization": f"Bearer {api_key}"})

    def _post(self, body: dict) -> dict:
        started = time.perf_counter()
        try:
            response = self._http.post("/chat/completions", json=body)
            if response.status_code >= 400:
                raise LLMUnavailable(f"the model endpoint answered {response.status_code}")
            data = response.json()
            message = data["choices"][0]["message"]
        except httpx.HTTPError as error:
            raise LLMUnavailable(type(error).__name__) from None  # never the request: it holds key and messages
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMUnavailable("the model endpoint sent no readable reply") from None
        usage = data.get("usage") or {}
        self.stats.add(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                       time.perf_counter() - started)
        return message

    def complete(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 512,
                 json_schema: dict | None = None, stop: list[str] | None = None) -> Message:
        """One model turn: text, or the tool calls the model wants made."""
        body: dict = {"model": self.name, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0}
        if tools is not None:
            body["tools"] = tools
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": json_schema}}
        if stop:
            body["stop"] = stop
        message = self._post(body)
        return Message(content=message.get("content") or "",
                       tool_calls=[_tool_call(c) for c in message.get("tool_calls") or []])

    def chat(self, messages: list[dict], max_tokens: int = 256, json_schema: dict | None = None,
             stop: list[str] | None = None) -> str:
        """The `ChatModel` interface the rest of the project uses."""
        return self.complete(messages, max_tokens=max_tokens, json_schema=json_schema, stop=stop).content

    def available(self) -> bool:
        """Whether the endpoint answers, checked at most every AVAILABLE_CACHE_S seconds."""
        now = self._clock()
        if self._checked and now - self._checked[0] < AVAILABLE_CACHE_S:
            return self._checked[1]
        try:
            response = self._http.get("/models", timeout=5.0)
            ok = response.status_code == 200 and isinstance(response.json().get("data"), list)
        except (httpx.HTTPError, ValueError, AttributeError):
            ok = False
        self._checked = (now, ok)
        return ok


def remote_chat_from_env(env: Mapping[str, str] | None = None) -> RemoteChat | None:
    """The remote model from PRV_LLM_URL / PRV_LLM_KEY / PRV_LLM_MODEL, or None when no URL is set."""
    env = os.environ if env is None else env
    url = env.get("PRV_LLM_URL")
    if not url:
        return None
    return RemoteChat(url, env.get("PRV_LLM_KEY", ""), env.get("PRV_LLM_MODEL") or DEFAULT_MODEL)


def main() -> int:
    """`python -m prv.llm.remote`: check the connection from this PC with the settings in the environment."""
    llm = remote_chat_from_env()
    if llm is None:
        print("PRV_LLM_URL is not set: paste the three lines the notebook printed, then run this again.")
        return 1
    if not llm.available():
        print("The model endpoint does not answer. Is the notebook still running? A new run gives a new URL and key.")
        return 1
    started = time.perf_counter()
    reply = llm.chat([{"role": "user", "content": "Reply with one short greeting."}], max_tokens=30)
    print(f"connected to {llm.name} in {time.perf_counter() - started:.1f} s: {reply.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
