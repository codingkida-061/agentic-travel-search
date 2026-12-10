"""HTTP API for the assistant.

    POST /api/chat      {"query": "...", "session_id": "..."} -> the travel agent's events, one JSON per line
                        (status, card, text, done; or error). Any message, including conversation.
    POST /api/ask       {"query": "...", "session_id": "..."} -> AskResponse (the fixed PRV pipeline)
    GET  /api/examples  example requests the recorded data can answer
    GET  /api/health    liveness

    uv run python -m prv.api.server --mode portal --portal-url http://127.0.0.1:8000
    uv run python -m prv.api.server --mode demo            (recorded fares, this machine only)

**Portal mode** (the B2B Portal assistant, the default): every /api route but health needs the agent's
portal sign-in (`Authorization: Bearer <token>` or the portal's `access_token` cookie), checked against
the portal backend and cached for a minute; questions are limited per agent; no LLM is loaded. Errors are
plain sentences in `{"detail": ...}`: never a status code, stack trace or the query text. In production it
runs behind the portal's reverse proxy at /assistant-api/ (portal-assistant/DEPLOY.md).

**Demo mode**: the recorded net fares, with fare-rule answers from the local model unless --no-llm; it
listens on 127.0.0.1 only. Queries are never written to disk, except the scrubbed query log of portal mode
(prv.api.querylog) when a salt is configured.
"""

import argparse
import hashlib
import json
import logging
import threading
import time
import traceback
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from prv.api.chat import ChatService
from prv.api.limits import ChatGate, RateLimiter
from prv.api.settings import Settings
from prv.portal.client import Agent, NotSignedIn, PortalClient, PortalUnavailable

logger = logging.getLogger("prv.api")

SIGN_IN = "Sign in to the B2B Portal to use the assistant."
TOO_MANY = "Too many questions in a minute; wait a moment."
PORTAL_DOWN = "The portal is not reachable right now."
FAILED = "The assistant hit an error; please try again."
NO_AGENT = "The chat agent is not set up on this server."
BUSY = "The assistant is busy right now; please ask again in a minute."
TOKEN_CACHE_S = 60.0


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=8, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class _SignIns:
    """Portal sign-in checks, cached per token (by hash) for a minute."""

    def __init__(self, portal: PortalClient) -> None:
        self.portal = portal
        self._seen: dict[str, tuple[float, Agent]] = {}
        self._lock = threading.Lock()

    def agent(self, token: str) -> Agent:
        key = hashlib.sha256(token.encode()).hexdigest()
        now = time.monotonic()
        with self._lock:
            hit = self._seen.get(key)
        if hit and now - hit[0] < TOKEN_CACHE_S:
            return hit[1]
        agent = self.portal.me(token)  # NotSignedIn / PortalUnavailable propagate
        with self._lock:
            self._seen[key] = (now, agent)
            if len(self._seen) > 5000:
                self._seen = {k: v for k, v in self._seen.items() if now - v[0] < TOKEN_CACHE_S}
        return agent


def _token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer ") and header[7:].strip():
        return header[7:].strip()
    return request.cookies.get("access_token") or None


def create_app(service: ChatService, *, portal: PortalClient | None = None, limiter: RateLimiter | None = None,
               query_log=None, travel_agent=None, tools_for=None, gate: ChatGate | None = None) -> FastAPI:
    """`travel_agent` (a `TravelAgent`) and `tools_for(agent) -> PortalTools` switch on POST /api/chat.
    `gate` caps the chats answered at once; past it the agent hears BUSY (503) straight away."""
    app = FastAPI(title="PRV travel assistant", docs_url=None, redoc_url=None, openapi_url=None)
    limiter = limiter or RateLimiter(20)
    gate = gate or ChatGate(24)
    sign_ins = _SignIns(portal) if portal is not None else None

    @app.exception_handler(NotSignedIn)
    def _not_signed_in(request: Request, error: NotSignedIn) -> JSONResponse:
        return JSONResponse({"detail": SIGN_IN}, status_code=401)

    @app.exception_handler(PortalUnavailable)
    def _portal_down(request: Request, error: PortalUnavailable) -> JSONResponse:
        logger.warning("portal unavailable: %s", error)
        return JSONResponse({"detail": PORTAL_DOWN}, status_code=503)

    @app.middleware("http")
    async def _failed(request: Request, call_next):
        # Answered here rather than in an Exception handler: Starlette re-raises after such a handler and
        # uvicorn would then log the full message, which may quote the agent's question. Logged: the type
        # and the frames only.
        try:
            return await call_next(request)
        except Exception as error:  # noqa: BLE001 - every unexpected error becomes the plain 500
            logger.error("request failed: %s\n%s", type(error).__name__,
                         "".join(traceback.format_tb(error.__traceback__)))
            return JSONResponse({"detail": FAILED}, status_code=500)

    def signed_in(request: Request) -> Agent | None:
        if sign_ins is None:
            return None  # demo mode
        token = _token(request)
        if token is None:
            raise NotSignedIn("no token")
        return sign_ins.agent(token)

    SignedIn = Annotated[Agent | None, Depends(signed_in)]  # the agent in portal mode, None in demo mode

    @app.post("/api/ask")
    def ask(body: AskRequest, agent: SignedIn) -> dict:
        if not limiter.allow(f"user:{agent.user_id}" if agent else f"session:{body.session_id}"):
            raise HTTPException(status_code=429, detail=TOO_MANY)
        query = body.query.strip()
        answer = service.ask(query, body.session_id, agent)
        if query_log is not None and agent is not None:
            query_log.record(agent, body.session_id, query, answer)
        return answer

    @app.post("/api/chat")
    def chat(body: AskRequest, agent: SignedIn):
        if travel_agent is None or tools_for is None or agent is None:
            raise HTTPException(status_code=503, detail=NO_AGENT)
        if not limiter.allow(f"user:{agent.user_id}"):
            raise HTTPException(status_code=429, detail=TOO_MANY)
        permit = gate.enter()
        if permit is None:
            raise HTTPException(status_code=503, detail=BUSY)
        query = body.query.strip()

        def lines():
            # errors after the first byte cannot change the status code: they end the stream as an event.
            # The place in the gate is given back when the stream ends, fails or is dropped (the background
            # task covers a client gone before the first line); giving it back twice frees it once.
            try:
                mode = None
                for event in travel_agent.stream(query, tools_for(agent), f"{agent.user_id}:{body.session_id}"):
                    mode = event.get("mode", mode)
                    yield json.dumps(event, ensure_ascii=False) + "\n"
                if query_log is not None:
                    query_log.record(agent, body.session_id, query, {"status": f"chat:{mode}", "plan": None})
            except NotSignedIn:
                yield json.dumps({"type": "error", "text": SIGN_IN}) + "\n"
            except PortalUnavailable:
                yield json.dumps({"type": "error", "text": PORTAL_DOWN}) + "\n"
            except Exception as error:  # noqa: BLE001 - the type and frames only, never the message
                logger.error("chat failed: %s\n%s", type(error).__name__,
                             "".join(traceback.format_tb(error.__traceback__)))
                yield json.dumps({"type": "error", "text": FAILED}) + "\n"
            finally:
                permit.leave()

        return StreamingResponse(lines(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                                 background=BackgroundTask(permit.leave))

    @app.get("/api/examples")
    def examples(agent: SignedIn) -> list[str]:
        return service.examples()

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "mode": "portal"} if portal is not None else service.health()

    return app


def check_settings(settings: Settings) -> None:
    if settings.mode not in ("portal", "demo"):
        raise ValueError(f"unknown mode {settings.mode!r}")
    if settings.mode == "portal" and not settings.portal_url:
        raise ValueError("portal mode needs the portal backend URL (PRV_PORTAL_URL or --portal-url)")
    if settings.mode == "demo" and settings.host not in ("127.0.0.1", "localhost"):
        raise ValueError("demo mode serves net fares without sign-in: it listens on 127.0.0.1 only")
    if not 1 <= settings.max_chats <= 32:
        # each streaming chat holds one of the server's ~40 worker threads; more load needs more copies
        raise ValueError("PRV_MAX_CHATS must be 1-32; run more copies (with PRV_REDIS_URL) for more")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the travel assistant API (settings also from PRV_* env)")
    parser.add_argument("--mode", choices=["portal", "demo"])
    parser.add_argument("--portal-url")
    parser.add_argument("--data", type=Path, help="folder with interim/offers.db and interim/fare_rules.jsonl")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--rate-limit", type=int)
    parser.add_argument("--query-log", type=Path, help="folder for the scrubbed query log (needs PRV_QUERY_LOG_SALT)")
    parser.add_argument("--no-llm", action="store_true", help="demo mode: answer fare questions only")
    return parser


def settings_from(argv: list[str] | None = None, env=None) -> Settings:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env(env)
    for field, value in (("mode", args.mode), ("portal_url", args.portal_url), ("data_dir", args.data),
                         ("host", args.host), ("port", args.port), ("rate_limit", args.rate_limit),
                         ("query_log_dir", args.query_log)):
        if value is not None:
            setattr(settings, field, value)
    settings.use_llm = settings.mode == "demo" and not args.no_llm
    return settings


def _say(message: str, started: float) -> None:
    print(f"[{time.perf_counter() - started:6.1f}s] {message}", flush=True)


def build_service(settings: Settings) -> tuple[ChatService, PortalClient | None]:
    from prv.calendar.probing import Exhaustive

    started = time.perf_counter()
    db_path = settings.data_dir / "interim" / "offers.db"
    if not db_path.exists():
        raise FileNotFoundError(f"no offer store at {db_path}")
    _say("offer store found", started)
    if settings.mode == "portal":
        from prv.estimate.fares import FareEstimator, load_samples

        portal = PortalClient(settings.portal_url)
        estimator = FareEstimator(load_samples(db_path, db_path.parent / "estimator_samples.json"))
        _say("fare estimator ready", started)
        service = ChatService(db_path, portal=portal, estimator=estimator, strategy=Exhaustive())
        _say("assistant ready (portal mode, no language model)", started)
        return service, portal
    policy = None
    if settings.use_llm:
        from prv.answer.policy import PolicyAnswerer
        from prv.llm.chat import LlamaCppChat
        from prv.rules.corpus import build_corpus, load_records
        from prv.rules.dense import CachedEmbedder, FastEmbedder
        from prv.rules.ground import GroundingChecker, OnnxNLI
        from prv.rules.retrieve import RuleRetriever

        data = settings.data_dir
        passages = build_corpus(load_records(data / "interim" / "fare_rules.jsonl"))
        _say(f"fare-rule corpus: {len(passages)} passages; embedding (cached after the first start)", started)
        retriever = RuleRetriever(passages, CachedEmbedder(FastEmbedder(), data / "interim" / "rule_vectors"))
        _say("rule search ready; loading the NLI model", started)
        checker = GroundingChecker(OnnxNLI())
        _say("loading the local LLM", started)
        policy = PolicyAnswerer(retriever, checker, LlamaCppChat(), {c for p in passages for c in p.carriers})
    service = ChatService(db_path, policy=policy, strategy=Exhaustive())
    _say("assistant ready (demo mode)", started)
    return service, None


def shared_state(settings: Settings):
    """The rate limiter and the conversation memory: in this process, or in Redis (PRV_REDIS_URL) so that
    several copies of the assistant can share the load behind one address."""
    from prv.agent.memory import InMemory, RedisMemory
    from prv.agent.travel_agent import MAX_CONVERSATIONS
    from prv.api.limits import RedisRateLimiter

    if not settings.redis_url:
        return RateLimiter(settings.rate_limit), InMemory(MAX_CONVERSATIONS)
    import redis

    client = redis.Redis.from_url(settings.redis_url, socket_timeout=2, socket_connect_timeout=2)
    return RedisRateLimiter(client, settings.rate_limit), RedisMemory(client)


def build_travel_agent(settings: Settings, service: ChatService, portal: PortalClient, memory=None):
    """The LangGraph agent and its per-agent tools. The LLM is remote (PRV_LLM_URL); without it, or when its
    GPU session is off, the agent answers fare requests through the rule-based planner."""
    from prv.agent.travel_agent import TravelAgent
    from prv.api.chat import now_ist
    from prv.llm.remote import remote_chat_from_env
    from prv.planners.rule_based import RuleBasedPlanner
    from prv.portal.tools import PortalTools

    started = time.perf_counter()
    rules = None
    vector_db = settings.data_dir / "interim" / "vector_db"
    if vector_db.exists():  # built by `python -m prv.rules.vector_store`
        from prv.rules.dense import FastEmbedder
        from prv.rules.vector_store import StoreRetriever, VectorStore, rules_tool

        rules = rules_tool(StoreRetriever(VectorStore(vector_db, FastEmbedder())))
        _say("fare rules loaded from the vector database", started)
    llm = remote_chat_from_env()
    _say("chat model: " + ("not configured (PRV_LLM_URL); rule-based answers only" if llm is None else
                           f"{llm.name}, " + ("reachable" if llm.available() else "NOT reachable right now")), started)

    def planner(today):
        return RuleBasedPlanner(service.served, today, airlines=service.airlines)

    def tools_for(agent):
        return PortalTools(portal, agent, estimator=service.estimator, rules=rules, clock=now_ist)

    return TravelAgent(llm, planner=planner, clock=now_ist, memory=memory), tools_for


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    settings = settings_from(argv)
    check_settings(settings)
    service, portal = build_service(settings)
    query_log = travel_agent = tools_for = None
    limiter, memory = shared_state(settings)
    if portal is not None:
        from prv.api.querylog import QueryLog

        query_log = QueryLog.from_settings(settings)
        travel_agent, tools_for = build_travel_agent(settings, service, portal, memory)
    app = create_app(service, portal=portal, limiter=limiter, query_log=query_log,
                     travel_agent=travel_agent, tools_for=tools_for, gate=ChatGate(settings.max_chats))
    print(f"listening on http://{settings.host}:{settings.port} ({settings.mode} mode)", flush=True)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
