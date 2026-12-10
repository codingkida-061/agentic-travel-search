"""Load test for the assistant's chat endpoint: virtual agents ask questions, each in its own conversation,
with a random pause between questions, and the run ends with a summary of outcomes and response times.

    uv run python scripts/load_test_chat.py --url https://staging.example/assistant-api \
        --tokens tokens.txt --users 200 --minutes 10 --think 60

--tokens: a file with one portal sign-in token per line (test agents on staging, never real ones). Tokens are
shared round-robin by the virtual agents and never printed. The per-agent rate limit (PRV_RATE_LIMIT) counts
per signed-in user, so use enough test agents, or raise the limit on staging, or "rate-limited" will dominate.

--think: mean seconds between one agent's questions. 400 agents online, each asking about once in 5 minutes,
is --users 400 --think 300. Run it against staging only: cache misses become live supplier searches.

Outcomes: ok (a reply and "done"), busy (503: past PRV_MAX_CHATS), rate-limited (429), error (an error event,
another status, or a stream without "done"), timeout. Times: to the first event (the agent sees progress)
and to the end of the reply.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx


@dataclass
class Result:
    outcome: str              # ok, busy, limited, error, timeout
    status: int | None
    first_event_s: float | None
    total_s: float
    mode: str | None          # llm or offline, from the "done" event


def default_queries(today: date | None = None) -> list[str]:
    """Shorthand (rule-based, no LLM) and free text (LLM), on dates 2-6 weeks ahead."""
    today = today or date.today()
    day = [f"{today + timedelta(days=d):%d%b}".upper() for d in (15, 22, 29, 36)]
    return [f"DEL-DXB {day[0]} 1ADT CHEAPEST", f"BOM-DEL {day[1]} 2ADT", f"DEL-BOM {day[2]} 1ADT 6E",
            f"BLR-DEL {day[3]} 1ADT CHEAPEST", "cheapest flight from delhi to dubai next friday",
            "compare fares delhi to mumbai over the next week", "is the indigo saver fare refundable?",
            "how much baggage does air india allow to dubai?"]


async def ask(client: httpx.AsyncClient, url: str, token: str, session_id: str, query: str,
              timeout_s: float) -> Result:
    started = time.perf_counter()
    first = mode = None
    try:
        async with client.stream("POST", f"{url}/chat", json={"query": query, "session_id": session_id},
                                 headers={"Authorization": f"Bearer {token}"}, timeout=timeout_s) as response:
            if response.status_code != 200:
                await response.aread()
                outcome = {503: "busy", 429: "limited"}.get(response.status_code, "error")
                return Result(outcome, response.status_code, None, time.perf_counter() - started, None)
            done = failed = False
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                if first is None:
                    first = time.perf_counter() - started
                event = json.loads(line)
                if event.get("type") == "error":
                    failed = True
                elif event.get("type") == "done":
                    done, mode = True, event.get("mode")
            outcome = "ok" if done and not failed else "error"
            return Result(outcome, 200, first, time.perf_counter() - started, mode)
    except httpx.TimeoutException:
        return Result("timeout", None, first, time.perf_counter() - started, None)
    except httpx.HTTPError:
        return Result("error", None, first, time.perf_counter() - started, None)


async def run(url: str, tokens: list[str], users: int, seconds: float, think_s: float, queries: list[str],
              timeout_s: float = 120.0, transport: httpx.AsyncBaseTransport | None = None) -> list[Result]:
    results: list[Result] = []
    deadline = time.perf_counter() + seconds
    rng = random.Random(7)

    async def agent(n: int, client: httpx.AsyncClient) -> None:
        token, session_id = tokens[n % len(tokens)], f"load-{uuid.uuid4().hex[:12]}"
        await asyncio.sleep(rng.uniform(0, think_s))  # agents do not all start at the same moment
        while time.perf_counter() < deadline:
            results.append(await ask(client, url.rstrip("/"), token, session_id, rng.choice(queries), timeout_s))
            await asyncio.sleep(rng.expovariate(1 / think_s) if think_s > 0 else 0)

    limits = httpx.Limits(max_connections=users, max_keepalive_connections=users)
    async with httpx.AsyncClient(transport=transport, limits=limits) as client:
        await asyncio.gather(*(agent(n, client) for n in range(users)))
    return results


def _pct(values: list[float], p: float) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.quantiles(values, n=100, method='inclusive')[p - 1]:.2f}"


def summary(results: list[Result], seconds: float) -> str:
    count = len(results)
    per_min = count / seconds * 60 if seconds else 0.0
    names = [("ok", "ok"), ("busy", "busy (503)"), ("limited", "rate-limited (429)"), ("error", "error"),
             ("timeout", "timeout")]
    outcomes = ", ".join(f"{label} {sum(r.outcome == key for r in results)}" for key, label in names)
    lines = [f"{count} questions in {seconds:g} s ({per_min:.1f} per minute)", f"outcomes: {outcomes}"]
    ok = [r for r in results if r.outcome == "ok"]
    modes = sorted({r.mode for r in ok if r.mode})
    if modes:
        lines.append("answered by: " + ", ".join(f"{m} {sum(r.mode == m for r in ok)}" for m in modes))
    lines.append("seconds            p50    p95    p99")
    for label, values in (("first event", [r.first_event_s for r in ok if r.first_event_s is not None]),
                          ("whole reply", [r.total_s for r in ok])):
        lines.append(f"{label:<16} {_pct(values, 50):>6} {_pct(values, 95):>6} {_pct(values, 99):>6}")
    for m in modes:
        values = [r.total_s for r in ok if r.mode == m]
        lines.append(f"{'reply, ' + m:<16} {_pct(values, 50):>6} {_pct(values, 95):>6} {_pct(values, 99):>6}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", required=True, help="the assistant API base, e.g. https://staging/assistant-api")
    parser.add_argument("--tokens", type=Path, required=True, help="file: one test agent's token per line")
    parser.add_argument("--users", type=int, default=50, help="virtual agents asking at the same time")
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--think", type=float, default=60.0, help="mean seconds between one agent's questions")
    parser.add_argument("--queries", type=Path, help="file: one question per line (default: a built-in mix)")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds before a question counts as timeout")
    args = parser.parse_args(argv)
    tokens = [t.strip() for t in args.tokens.read_text(encoding="utf-8").splitlines() if t.strip()]
    if not tokens:
        parser.error("the tokens file is empty")
    queries = default_queries()
    if args.queries:
        queries = [q.strip() for q in args.queries.read_text(encoding="utf-8").splitlines() if q.strip()]
    seconds = args.minutes * 60
    print(f"{args.users} virtual agents, {len(tokens)} sign-ins, {args.minutes:g} min, "
          f"about {args.users * 60 / args.think:.0f} questions per minute expected", flush=True)
    results = asyncio.run(run(args.url, tokens, args.users, seconds, args.think, queries, args.timeout))
    print(summary(results, seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
