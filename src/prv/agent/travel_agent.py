"""The travel agent: an LLM that reads any message, plans, and calls the portal tools, as a LangGraph loop.

    model ──(tool calls)──► tools ──► model ── … ──(text)──► verify ──► done
                                                               └─(a figure not in any tool result)─► model, once

- **model**: one LLM turn with the tool schemas. After MAX_STEPS tool rounds it must answer in text.
- **tools**: runs each call through `PortalTools.call`. A wrong tool name or argument comes back to the model
  as an error result. Each successful result is also a *card* for the UI: the card is the tool's own data,
  never the model's wording.
- **verify**: every figure of 1,000 or more in the reply must appear in a tool result of this conversation
  (or in what the user typed). If not, the model is told which figures and asked once to rewrite; if it
  still invents one, the reply is replaced by a summary built from the tool results. A price is therefore
  never shown unless a tool returned it.

When the model is not reachable (a free GPU session that stopped), fare requests the rule-based planner can
read still run through the same tools and are answered with the summary; anything else gets an honest
"the chat model is offline". Conversations are kept per signed-in user and session and never share state.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from prv.agent.memory import InMemory, Memory
from prv.llm.remote import LLMUnavailable
from prv.planners.rule_based import PlanningError
from prv.schema import PlanType

MAX_STEPS = 5
MAX_HISTORY = 12       # messages kept per conversation
MAX_CONVERSATIONS = 500
CARD_TYPES = {"search_fares": "fares", "compare_suppliers": "comparison", "fare_calendar": "calendar",
              "fare_rules_search": "rules"}
STATUS = {"search_fares": "Checking the portal cache, then live suppliers…",
          "compare_suppliers": "Comparing suppliers…", "fare_calendar": "Building the fare calendar…",
          "fare_rules_search": "Reading the fare rules…"}
THINKING = "Thinking…"
OFFLINE = "The chat model is offline right now"
NO_PRICE = "I can only quote prices from a search. Tell me the route and date and I'll look it up."
NO_ANSWER = "Sorry, I couldn't put an answer together. Please ask again, with the route and date if it's about fares."

SYSTEM = """You are the fare assistant inside the GhaiTravels B2B Portal. The person you are talking to is a
signed-in travel agent: speak to them as "you".
Today is {today}.

How to work:
- For fares, supplier comparison, the cheapest day, or fare rules, call a tool. Never state a price, a flight
  or a rule from memory: only what a tool returned in this conversation.
- Pass places and dates to the tools exactly as the agent wrote them ("Mumbai", "BOM", "tomorrow",
  "next Friday", "3 Dec"): the tools work out the airport code and the date. Never convert a date yourself.
  When you mention the date in a reply, use the "day" the tool returned. If the route or the date is
  missing, ask one short question.
- Keep replies short: the answer first, then at most two useful details. The app shows the full results as
  cards under your reply, so do not list every offer.
- Prices are in INR, per person, at this agency's prices. Say when a price is an estimate or not live.
- For fare rules, answer only from the passages returned; if they do not say, say that you could not find it.
- You cannot book, hold, change or cancel anything. Never offer to book or to help with a booking; if
  asked, say: "I can't book, but you can book it from the portal's search page (the button under the fares)."
- For greetings and small talk, reply briefly and offer to search."""

_NUMBER = re.compile(r"\d[\d,]*")
_MONEY_BEFORE = re.compile(r"(?:₹|rs\.?|inr)\s*$", re.IGNORECASE)


class State(TypedDict, total=False):
    messages: list[dict]
    tools: Any
    user_text: str
    known: set[int]
    results: list[dict]        # {"tool", "arguments", "result", "ms"} of this turn
    pending: list
    steps: int
    retried: bool
    text: str
    verified: str


@dataclass
class AgentReply:
    text: str
    cards: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    mode: str = "llm"          # llm | offline
    verified: str = "ok"       # ok | replaced (the model's reply was replaced by the tool summary)


# --- figures ----------------------------------------------------------------------------------------


def _ints(text: str) -> list[tuple[int, int]]:
    """(value, start) of every digit run in a text, commas removed."""
    found = []
    for match in _NUMBER.finditer(text):
        digits = match.group(0).replace(",", "")
        if digits:
            found.append((int(digits), match.start()))
    return found


def _figures(value: Any, out: set[int]) -> set[int]:
    if isinstance(value, bool) or value is None:
        return out
    if isinstance(value, (int, float)):
        out.add(int(value))
    elif isinstance(value, str):
        out.update(n for n, _ in _ints(value))
    elif isinstance(value, dict):
        for item in value.values():
            _figures(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _figures(item, out)
    return out


def numbers_not_in_results(text: str, results: list, user_text: str = "", known: set[int] | None = None) -> list[int]:
    """Figures of 1,000 or more in `text` that no tool result, the user or an earlier turn supplied. A bare
    year (1900-2100) is not a figure unless it is written as money."""
    allowed = _figures(results, set()) | {n for n, _ in _ints(user_text)} | (known or set())
    # a difference or a sum of two supplied figures is derived from them, not invented ("cheaper by ...")
    amounts = sorted(n for n in allowed if n >= 100)
    derived = {b - a for i, a in enumerate(amounts) for b in amounts[i + 1:]} | \
              {a + b for i, a in enumerate(amounts) for b in amounts[i:]}
    allowed |= derived
    bad = []
    for number, start in _ints(text):
        money = bool(_MONEY_BEFORE.search(text[:start]))
        if number < 1000 or (1900 <= number <= 2100 and not money):
            continue
        if number not in allowed and number not in bad:
            bad.append(number)
    return bad


# --- deterministic summaries of tool results ----------------------------------------------------------


def _inr(amount: int) -> str:
    return f"₹{amount:,}"


def summarise(tool: str, result: dict) -> str:
    """One or two sentences built only from a tool result: the offline answer and the replacement for a
    reply that failed verification."""
    if "error" in result:
        return str(result["error"])
    where = f"on {result.get('route')} for {result.get('date')}"
    if tool == "search_fares":
        best = result.get("cheapest")
        if not best:
            return f"No fares found {where}. {result.get('note', '')}".strip()
        leaving = f", departing {best['departs']}" if best.get("departs") else ""
        return (f"Cheapest {where}: {best['flight']} at {_inr(best['price_per_person'])} per person{leaving} "
                f"({best['source']}). {result['found']} options found.")
    if tool == "compare_suppliers":
        airlines = ", ".join(f"{o['airline']} {_inr(o['price_per_person'])}" for o in result.get("by_airline", []))
        if not airlines:
            return f"No fares found {where}."
        text = f"Cheapest by airline {where}: {airlines}."
        for group in result.get("same_flight", [])[:2]:
            first = group["sellers"][0]
            text += (f" {group['flight']} is cheapest from {first['supplier']} at {_inr(first['price_per_person'])}"
                     f", {_inr(group['saving'])} less than the dearest seller.")
        return text
    if tool == "fare_calendar":
        days = result.get("days", [])
        best = next((d for d in days if d["date"] == result.get("cheapest_real_date")), None)
        estimates = sum(1 for d in days if d["source"] and "Estimate" in d["source"])
        if best:
            text = f"Cheapest day with a real fare on {result.get('route')}: {best['date']} at " \
                   f"{_inr(best['price_per_person'])} per person."
        else:
            text = f"No cached fares on {result.get('route')} in these {len(days)} days."
        return text + (f" {estimates} days show estimates, not bookable fares." if estimates else "")
    if tool == "fare_rules_search":
        passages = result.get("passages", [])
        if not passages:
            return "I could not find a fare rule for that."
        first = passages[0]
        quote = " ".join(first["text"].split())[:240]
        return f"From {first['title'] or 'the fare rules'} ({', '.join(first['airlines'])}): “{quote}”"
    return ""


# --- the agent --------------------------------------------------------------------------------------


class TravelAgent:
    def __init__(self, llm, planner: Callable[[date], Any] | None = None,
                 clock: Callable[[], date | datetime] | None = None, memory: Memory | None = None) -> None:
        self.llm, self.planner = llm, planner
        self.clock = clock or date.today
        self.memory = memory or InMemory(MAX_CONVERSATIONS)
        self.graph = self._build()

    def _today(self) -> date:
        now = self.clock()
        return now.date() if isinstance(now, datetime) else now

    # --- graph ---------------------------------------------------------------------------------------

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("model", self._model)
        graph.add_node("tools", self._tools)
        graph.add_node("verify", self._verify)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", lambda s: "tools" if s.get("pending") else "verify")
        graph.add_edge("tools", "model")
        graph.add_conditional_edges("verify", lambda s: END if s.get("verified") else "model")
        return graph.compile()

    def _model(self, state: State) -> dict:
        get_stream_writer()({"type": "status", "text": THINKING})
        may_call = state["steps"] < MAX_STEPS and not state["retried"]
        message = self.llm.complete(state["messages"], tools=state["tools"].specs() if may_call else None)
        if message.tool_calls and may_call:
            calls = [{"id": c.id, "type": "function",
                      "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                     for c in message.tool_calls]
            return {"messages": [*state["messages"], {"role": "assistant", "content": message.content,
                                                      "tool_calls": calls}],
                    "pending": message.tool_calls, "steps": state["steps"] + 1}
        return {"pending": [], "text": message.content.strip()}

    def _tools(self, state: State) -> dict:
        writer = get_stream_writer()
        messages, results = list(state["messages"]), list(state["results"])
        for call in state["pending"]:
            writer({"type": "status", "text": STATUS.get(call.name, "Working…")})
            started = time.perf_counter()
            arguments = _asked_only(call.arguments, [m["content"] for m in messages if m["role"] == "user"])
            if call.raw_arguments and not call.arguments and call.raw_arguments.strip() not in ("", "{}"):
                result = {"error": f"the arguments for {call.name} were not valid JSON"}
            else:
                result = state["tools"].call(call.name, arguments)
            results.append({"tool": call.name, "arguments": arguments, "result": result,
                            "ms": round((time.perf_counter() - started) * 1000)})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False)})
            if "error" not in result and call.name in CARD_TYPES:
                writer({"type": "card", "card": {"type": CARD_TYPES[call.name], "data": result}})
        return {"messages": messages, "results": results, "pending": []}

    def _verify(self, state: State) -> dict:
        text = state["text"]
        results = [r["result"] for r in state["results"]]
        bad = numbers_not_in_results(text, results, state["user_text"], state["known"])
        if text and not bad:
            return {"verified": "ok"}
        if not state["retried"]:
            reason = (f"Your reply used figures that are not in the tool results: {', '.join(map(str, bad))}. "
                      if bad else "Your reply was empty. ")
            return {"retried": True, "messages": [
                *state["messages"], {"role": "assistant", "content": text},
                {"role": "user", "content": reason + "Rewrite it using only figures the tools returned. If you "
                                                     "have none, ask for the route and date instead."}]}
        return {"verified": "replaced", "text": _fallback(state["results"], invented=bool(bad))}

    # --- running -------------------------------------------------------------------------------------

    def stream(self, text: str, tools, conversation: str) -> Iterator[dict]:
        """Events for the UI as they happen: status, card, then the reply text, then done."""
        history, known = self.memory.load(conversation)
        cards: list[dict] = []
        final: State | None = None
        if self.llm is not None and self.llm.available():
            state: State = {"messages": [{"role": "system", "content": self._system()},
                                         *history, {"role": "user", "content": text}],
                            "tools": tools, "user_text": text, "known": known, "results": [], "pending": [],
                            "steps": 0, "retried": False, "text": "", "verified": ""}
            try:
                for kind, chunk in self.graph.stream(state, stream_mode=["custom", "values"]):
                    if kind == "values":
                        final = chunk
                        continue
                    if chunk["type"] == "card":
                        cards.append(chunk["card"])
                    yield chunk
            except LLMUnavailable:
                final = None
        if final is not None and final.get("verified"):
            reply, mode, verified, results = final["text"], "llm", final["verified"], final["results"]
        else:
            reply, results = self._offline(text, tools)
            mode, verified = "offline", "ok"
            for result in results:
                if "error" not in result["result"]:
                    card = {"type": CARD_TYPES[result["tool"]], "data": result["result"]}
                    if card not in cards:
                        cards.append(card)
                        yield {"type": "card", "card": card}
        self._remember(conversation, text, reply, results)
        yield {"type": "text", "text": reply}
        yield {"type": "done", "mode": mode, "verified": verified,
               "steps": [{"tool": r["tool"], "ms": r["ms"]} for r in results],
               "suggestions": self._suggestions(cards, offline=mode == "offline")}

    def reply(self, text: str, tools, conversation: str) -> AgentReply:
        out = AgentReply(text="")
        for event in self.stream(text, tools, conversation):
            if event["type"] == "card":
                out.cards.append(event["card"])
            elif event["type"] == "text":
                out.text = event["text"]
            elif event["type"] == "done":
                out.mode, out.verified = event["mode"], event["verified"]
                out.steps, out.suggestions = event["steps"], event["suggestions"]
        return out

    def _system(self) -> str:
        today = self._today()
        return SYSTEM.format(today=f"{today:%A} {today.isoformat()}")

    def _remember(self, conversation: str, text: str, reply: str, results: list[dict]) -> None:
        history, known = self.memory.load(conversation)
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        self.memory.save(conversation, history[-MAX_HISTORY:], _figures([r["result"] for r in results], known))

    # --- without the model ---------------------------------------------------------------------------

    def _offline(self, text: str, tools) -> tuple[str, list[dict]]:
        """A fare request the rule-based planner can read still runs through the tools."""
        example = f"DEL-DXB {(self._today() + timedelta(days=14)):%d%b}".upper() + " 1ADT CHEAPEST"
        sorry = f"{OFFLINE}, so I can only read fare requests like “{example}”."
        if self.planner is None:
            return sorry, []
        try:
            plan = self.planner(self._today()).plan(text)
        except (PlanningError, ValueError):
            return sorry, []
        if plan.type is PlanType.POLICY:
            name, arguments = "fare_rules_search", {"query": plan.question}
        elif plan.type is not PlanType.FARE:
            return sorry, []
        elif plan.date_flex_days >= 3:
            name, arguments = "fare_calendar", {
                "origin": plan.origin, "dest": plan.dest, "days": 2 * plan.date_flex_days + 1,
                "start_date": (plan.date - timedelta(days=plan.date_flex_days)).isoformat(), "adults": plan.pax.adt}
        else:
            name, arguments = "search_fares", {
                "origin": plan.origin, "dest": plan.dest, "date": plan.date.isoformat(), "adults": plan.pax.adt,
                "children": plan.pax.chd, "infants": plan.pax.inf, "max_price_per_person": plan.max_price_per_pax,
                "baggage_kg": plan.baggage_kg, "airline": plan.airline}
        started = time.perf_counter()
        result = tools.call(name, arguments)
        record = {"tool": name, "arguments": arguments, "result": result,
                  "ms": round((time.perf_counter() - started) * 1000)}
        return f"{summarise(name, result)} ({OFFLINE}, so this is a basic answer.)", [record]

    def _suggestions(self, cards: list[dict], offline: bool = False) -> list[str]:
        if offline:  # only what the rule-based reader can answer
            day = f"{(self._today() + timedelta(days=14)):%d%b}".upper()
            return [f"DEL-DXB {day} 1ADT CHEAPEST", f"DEL-BOM {day} 1ADT CHEAPEST"]
        last = cards[-1]["type"] if cards else None
        if last == "fares":
            return ["Compare suppliers", "Cheapest day that week", "Add 20 kg baggage"]
        if last == "comparison":
            return ["Cheapest day that week", "Fare rules for the cheapest"]
        if last == "calendar":
            return ["Search the cheapest day", "Compare suppliers that day"]
        if last == "rules":
            return ["Search fares for this airline"]
        day = self._today() + timedelta(days=14)
        return [f"Cheapest Delhi to Dubai on {day:%d %b}", "Compare suppliers DEL to BOM next Friday",
                "Cheapest day next week DEL to DXB"]


_FILTERS = ("max_price_per_person", "baggage_kg")


def _asked_only(arguments: dict, user_texts: list[str]) -> dict:
    """The tool arguments without a budget or baggage filter the user never typed. The model sometimes adds
    one on its own, and a filter nobody asked for silently hides valid flights. The number must appear in
    the user's own messages of this conversation ("18000", "18,000" or "18k")."""
    said = " ".join(user_texts).lower()
    numbers = {n for n, _ in _ints(said)}
    numbers |= {int(float(k) * 1000) for k in re.findall(r"(\d+(?:\.\d+)?)\s*k\b", said)}
    return {key: value for key, value in arguments.items()
            if key not in _FILTERS or value is None or (isinstance(value, (int, float)) and int(value) in numbers)}


def _fallback(results: list[dict], invented: bool = True) -> str:
    """The reply when the model's own failed verification: the last result of each tool, summarised."""
    last: dict[str, dict] = {}
    for record in results:
        last[record["tool"]] = record["result"]
    parts = [summarise(tool, result) for tool, result in last.items()]
    return " ".join(p for p in parts if p) or (NO_PRICE if invented else NO_ANSWER)
