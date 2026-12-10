"""The chat assistant: the PRV agent over the recorded offers and fare rules, one conversation per session.

Two modes:

- **portal** (`portal` given): the B2B Portal assistant for signed-in agents. Each date's prices come from
  the portal's search cache, else the recorded supplier responses, always at the agent's agency price
  (`prv.portal.fares`); a calendar day or a request with neither gets an estimate from the recorded month
  (`prv.estimate.fares`), priced by the portal, and every fare answer links to the portal's own search.
  Supplier names follow the agent's `supplier.view` permission. No live search is ever run.
- **demo** (no portal): the recorded net fares, labelled as such, for the thesis demo on this machine.

Fare and calendar questions go through the PRV pipeline (planner -> fare tool -> verifier -> reflector) with
no LLM, so every number is copied from a supplier response or the portal. Fare-rule questions use the policy
answerer when one is given (demo mode only); otherwise the assistant says it cannot answer them yet.

A short follow-up that is not a full request ("30kg", "AI only") is read together with the previous fare
request of the same agent and session; the answer says so. Conversations never share anything. The planner
reads dates against the clock on every request, so a server left running past midnight stays right. Each
worker thread has its own read-only connection; only the policy answerer's model is serialised.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import date, datetime, time
from pathlib import Path
from urllib.parse import urlencode

from prv.agent.graph import PRVAgent
from prv.answer.compose import Answer, PriceEstimate
from prv.api.contract import IST, to_ask_response
from prv.api.recorded import RecordedFareTool
from prv.normalize.airports import default_resolver
from prv.normalize.dates import to_gds
from prv.planners.rule_based import PlanningError, RuleBasedPlanner
from prv.portal.client import Agent, PortalClient, PriceItem
from prv.portal.fares import LayeredFareTool, round_up_rupees
from prv.reflect.ladder import load_nearby
from prv.schema import PlanType, SearchPlan
from prv.tools.offer_search import offer_airlines, offer_airports, open_offers

MAX_SESSIONS = 500
SEARCH_PAGE = "/app/search/results"  # the portal results page; the portal router adds its /b2b-portal base

# Candidates from the small searches table; each is then confirmed with one indexed offer lookup (scanning
# the joined offers table instead took 40 s on 500k offers).
_CANDIDATES_SQL = """
    SELECT origin, destination, departure_date, count(*) AS n FROM searches
    WHERE trip_type = 'ONEWAY' AND children = 0 AND infants = 0 AND departure_date >= ?
    GROUP BY 1, 2, 3 ORDER BY n DESC, departure_date
"""
_USABLE_SQL = """
    SELECT 1 FROM searches s JOIN offers o USING (search_id)
    WHERE s.origin = ? AND s.destination = ? AND s.departure_date = ?
      AND s.trip_type = 'ONEWAY' AND s.children = 0 AND s.infants = 0
      AND o.bound = 0 AND o.currency = 'INR' AND o.price_adt IS NOT NULL
      AND o.origin = s.origin AND o.destination = s.destination AND o.departure_date = s.departure_date
    LIMIT 1
"""


def now_ist() -> datetime:
    return datetime.now(IST)


def search_link(plan: SearchPlan) -> str:
    """The portal's own search results page for this request, in the link format it reads."""
    params: dict[str, object] = {"from": plan.origin, "to": plan.dest, "trip": "One Way",
                                 "depart": plan.date.isoformat(), "class": "Economy", "adults": plan.pax.adt}
    if plan.pax.chd:
        params["children"] = plan.pax.chd
    if plan.pax.inf:
        params["infants"] = plan.pax.inf
    if plan.airline:
        params["airlines"] = plan.airline
    return f"{SEARCH_PAGE}?{urlencode(params)}"


class ChatService:
    def __init__(self, db_path: Path | str, *, portal: PortalClient | None = None, estimator=None, policy=None,
                 strategy=None, nearby: dict[str, list[str]] | None = None,
                 clock: Callable[[], datetime] | None = None, today: date | None = None) -> None:
        self.db_path = Path(db_path)
        self.portal, self.estimator, self.policy, self.strategy = portal, estimator, policy, strategy
        self.nearby = load_nearby() if nearby is None else nearby
        if clock is None:
            clock = (lambda: datetime.combine(today, time(12), IST)) if today else now_ist
        self.clock = clock
        self._local = threading.local()
        self.served, self.airlines = offer_airports(self.conn), offer_airlines(self.conn)
        self.previous: dict[str, str] = {}  # conversation -> last fare request text
        self._memory = threading.Lock()
        self.lock = threading.Lock()  # the policy answerer's local model is not thread-safe
        self._examples: dict[tuple[int, date], list[str]] = {}

    @property
    def conn(self) -> sqlite3.Connection:
        """This thread's read-only connection to the offer store."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._local.conn = open_offers(self.db_path)
        return conn

    def _planner(self, today: date) -> RuleBasedPlanner:
        return RuleBasedPlanner(self.served, today, airlines=self.airlines)

    def _query_for(self, query: str, conversation: str, today: date) -> tuple[str, bool]:
        """The text to plan from: the query, or the query read with the conversation's previous fare request."""
        planner = self._planner(today)
        with self._memory:
            previous = self.previous.get(conversation)
        try:
            planner.plan(query)
            return query, False
        except PlanningError:
            pass
        # Only a follow-up that names no route of its own may borrow from the previous request ("30kg",
        # "12 oct"): a request with its own route that fails to parse (an unknown airport, say) must never be
        # answered for another route.
        if previous is None or planner.mentions_route(query):
            return query, False
        combined = f"{query} {previous}"  # the follow-up first: its values win
        try:
            plan = planner.plan(combined)
        except PlanningError:
            return query, False
        return (combined, True) if plan.type in (PlanType.FARE, PlanType.COMPOSITE) else (query, False)

    def _remember(self, conversation: str, text: str) -> None:
        with self._memory:
            self.previous.pop(conversation, None)
            self.previous[conversation] = text
            if len(self.previous) > MAX_SESSIONS:
                self.previous.pop(next(iter(self.previous)))

    def ask(self, query: str, session_id: str, agent: Agent | None = None) -> dict:
        if self.portal is not None and agent is None:
            raise ValueError("portal mode answers signed-in agents only")
        now = self.clock()
        today = now.date()
        conversation = f"{agent.user_id}:{session_id}" if agent else f"demo:{session_id}"
        text, combined = self._query_for(query, conversation, today)
        recorded = RecordedFareTool(self.conn)
        tool = recorded if self.portal is None else LayeredFareTool(self.portal, agent, recorded, now=self.clock)
        pipeline = PRVAgent(self._planner(today), tool, nearby=self.nearby, strategy=self.strategy,
                            policy=self.policy)
        if self.policy is not None:
            with self.lock:
                answer = pipeline.ask(text)
        else:
            answer = pipeline.ask(text)
        answer = answer.model_copy(update={"query": query})
        if answer.plan is not None and answer.plan.type is PlanType.FARE:
            self._remember(conversation, text)
        if self.portal is not None:
            answer = self._portal_extras(answer, tool, agent, today)
        note = self._note(tool, text[len(query) + 1:] if combined else None, answer)
        return to_ask_response(answer, uuid.uuid4().hex[:12], "recorded" if self.portal is None else "portal", note,
                               self.conn, can_see_supplier=agent.can_see_supplier if agent else True, now=now)

    # --- portal mode: sources, estimates and the search link ------------------------------------------------

    def _portal_extras(self, answer: Answer, tool: LayeredFareTool, agent: Agent, today: date) -> Answer:
        plan = answer.plan
        if plan is None or plan.type is not PlanType.FARE:
            return answer
        update: dict = {"search_link": search_link(answer.asked or plan)}
        if answer.calendar is not None:
            empty = [d.date for d in answer.calendar.days if not tool.sources.get(d.date) and d.price is None]
            estimates = self._priced_estimates(plan, empty, today, agent, tool)
            days = []
            for day in answer.calendar.days:
                source, estimate = tool.sources.get(day.date), estimates.get(day.date)
                if source:
                    day = day.model_copy(update={"source": source, "observed_at": tool.captures.get(day.date)})
                elif estimate is not None:
                    day = day.model_copy(update={"price": estimate.typical, "low": estimate.low,
                                                 "high": estimate.high, "source": "estimate"})
                days.append(day)
            update["calendar"] = answer.calendar.model_copy(update={"days": days})
        elif answer.best is None and not answer.split and not any(tool.sources.values()):
            update["estimate"] = self._priced_estimates(plan, [plan.date], today, agent, tool).get(plan.date)
        return answer.model_copy(update=update)

    def _priced_estimates(self, plan: SearchPlan, days: list[date], today: date, agent: Agent,
                          tool: LayeredFareTool) -> dict[date, PriceEstimate]:
        """The estimates of these days at the agency's price, in one portal call. A day whose estimate the
        portal could not price (supplier off for the agency) gets none: never an unpriced estimate."""
        if self.estimator is None:
            return {}
        found = {day: est for day in days
                 if (est := self.estimator.estimate(plan.origin, plan.dest, day, today)) is not None}
        if not found:
            return {}
        tool.check_deadline()
        items = [PriceItem(supplier=est.supplier, amount=float(value))
                 for est in found.values() for value in (est.low, est.typical, est.high)]
        priced = self.portal.price(agent.token, items)
        out = {}
        for k, (day, est) in enumerate(found.items()):
            low, typical, high = priced[3 * k:3 * k + 3]
            if all(p.allowed and p.price is not None for p in (low, typical, high)):
                out[day] = est.model_copy(update={"low": round_up_rupees(low.price),
                                                  "typical": round_up_rupees(typical.price),
                                                  "high": round_up_rupees(high.price)})
        return out

    # --- the note under each answer -------------------------------------------------------------------------

    def _note(self, tool, combined_with: str | None, answer: Answer) -> str | None:
        parts = []
        if combined_with:
            parts.append(f"Read together with your previous search “{combined_with}”.")
        fare = answer.plan is not None and answer.plan.type is not PlanType.POLICY and answer.status.value != "clarify"
        if self.portal is not None:
            if any(tool.sources.values()):
                parts.append("Each price says where it came from: the portal's search cache or recorded supplier "
                             "responses, at your agency's price. Confirm with a live search before booking.")
            elif answer.estimate is not None:
                parts.append("No cached or recorded price for this route and date; the range is an estimate from "
                             "the recorded month, not a bookable fare. Search the portal for live fares.")
            elif fare:
                parts.append("No cached or recorded price for this route and date. Search the portal for live fares.")
        elif tool.captures:
            days = sorted({observed[:10] for observed in tool.captures.values()})
            when = days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"
            parts.append(f"Fares from supplier responses recorded on {when} (not live, before agency markup). "
                         "Confirm with a live search before booking.")
        elif fare:
            parts.append("No recorded supplier responses for this route and date.")
        return " ".join(parts) or None

    # --- health and examples ----------------------------------------------------------------------------------

    def health(self) -> dict:
        """From the store's meta table and the searches table: never a scan of the offers."""
        count = self.conn.execute("SELECT value FROM meta WHERE key = 'offers'").fetchone()
        first, last = self.conn.execute("SELECT min(ts), max(ts) FROM searches").fetchone()
        return {"status": "ok", "offers": int(count[0]) if count else None, "recorded_from": first,
                "recorded_to": last, "policy_answers": self.policy is not None}

    def examples(self, limit: int = 6) -> list[str]:
        """Fare requests the recorded data can answer: the most searched routes, one date each (cached per day)."""
        key = (limit, self.clock().date())
        if key not in self._examples:
            self._examples[key] = self._find_examples(limit)
        return self._examples[key]

    def _find_examples(self, limit: int) -> list[str]:
        out, routes = [], set()
        resolver = default_resolver()
        today = self.clock().date().isoformat()
        for origin, dest, day, _ in self.conn.execute(_CANDIDATES_SQL, (today,)).fetchall():
            if (origin, dest) in routes or not (resolver.is_code(origin) and resolver.is_code(dest)):
                continue
            if self.conn.execute(_USABLE_SQL, (origin, dest, day)).fetchone() is None:
                continue
            routes.add((origin, dest))
            out.append(f"{origin}-{dest} {to_gds(date.fromisoformat(day))} 1ADT CHEAPEST")
            if len(out) == limit:
                break
        return out

