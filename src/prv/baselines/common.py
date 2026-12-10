"""What every baseline shares: one final-answer format, offers as text rows, and the same two tools as PRV.

The tools are PRV's own retrieval (the snapshot's real offers; the fare-rule retriever), so a baseline
sees the same evidence PRV sees. What a baseline lacks is the verifier, the reflector and the grounding
check: the LLM decides alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from prv.answer.policy import LABELS
from prv.llm.chat import parse_json
from prv.normalize.dates import parse_travel_date
from prv.rules.retrieve import RuleRetriever, top_passages
from prv.schema import FlightOption
from prv.tools.offer_search import offer_options

MAX_ROWS = 20

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["fare", "policy"]},
        "offer_id": {"type": ["integer", "null"]},
        "price": {"type": ["integer", "null"]},
        "label": {"anyOf": [{"type": "string", "enum": list(LABELS)}, {"type": "null"}]},
        "amount": {"type": ["string", "null"]},
    },
    "required": ["kind", "offer_id", "price", "label", "amount"],
}

FINAL_INSTRUCTIONS = (
    'Final answer: JSON {"kind": "fare" or "policy", "offer_id": ..., "price": ..., "label": ..., "amount": ...}. '
    "For a flight request: offer_id is the id of the best offer that meets EVERY condition of the request "
    "(cheapest unless the request says otherwise) and price its price per adult; offer_id null if none meets "
    "them. For a fare-rule question: label is one of non_refundable, partially_refundable, refundable, allowed, "
    "not_allowed, amount, not_stated; amount holds the amount with its currency when label is amount. Use null "
    "for fields that do not apply."
)


@dataclass
class SystemAnswer:
    status: str                          # answered | abstain | error
    kind: str | None = None              # fare | policy
    offer_id: int | None = None
    price: int | None = None
    label: str | None = None
    amount: str | None = None
    error: str | None = None
    steps: list[str] = field(default_factory=list)


_NULLS = {"null", "none", ""}


def _clean(value):
    """Small models write the string "null" for JSON null; read it as null."""
    return None if isinstance(value, str) and value.strip().lower() in _NULLS else value


def final_answer(reply: str | dict | None) -> SystemAnswer:
    """Read a final answer leniently: the systems are scored on what they answer, not on JSON slips
    ("null" strings, the answer nested one level down, a missing `kind` the fields make clear)."""
    data = reply if isinstance(reply, dict) else parse_json(reply or "")
    if isinstance(data, dict) and "kind" not in data and isinstance(data.get("answer"), dict):
        data = data["answer"]
    if not isinstance(data, dict):
        return SystemAnswer(status="error", error="unreadable final answer")
    data = {key: _clean(value) for key, value in data.items()}
    kind = data.get("kind")
    if kind not in ("fare", "policy"):
        kind = ("fare" if _int(data.get("offer_id")) is not None
                else "policy" if data.get("label") in LABELS else None)
    if kind is None:
        if all(data.get(key) is None for key in ("offer_id", "price", "label", "amount")):
            return SystemAnswer(status="abstain")  # it claims nothing: no answer, not an unreadable one
        return SystemAnswer(status="error", error="unreadable final answer")
    answer = SystemAnswer(status="abstain", kind=kind, offer_id=_int(data.get("offer_id")),
                          price=_int(data.get("price")), label=data.get("label"), amount=data.get("amount"))
    if answer.kind == "fare" and answer.offer_id is not None:
        answer.status = "answered"
    if answer.kind == "policy" and answer.label in LABELS and answer.label != "not_stated":
        answer.status = "answered"
    return answer


def _int(value) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def offer_row(option: FlightOption) -> str:
    when = f"{option.flight_date.isoformat()}" + (f" {option.dep_time}" if option.dep_time else "")
    baggage = f"checked baggage {option.baggage_kg} kg" if option.baggage_kg is not None else \
        "checked baggage not stated"
    seats = f"{option.seats_left} seats left" if option.seats_left is not None else "seats not stated"
    return (f"offer {option.segment_id}: {option.airline} {option.flight_number} {option.origin}-{option.dest} "
            f"{when}, Rs {option.fare_per_pax} per adult, {baggage}, {seats}")


class FareSearch:
    """search_fares(origin, dest, date, flex_days): the snapshot's offers on a route and date window, cheapest
    first, at most `max_rows` (as a real search API would page them)."""

    description = ("search_fares(origin, dest, date, flex_days=0): flight offers between two IATA airport "
                   "codes on a date (YYYY-MM-DD or '12 Oct'), +- flex_days, cheapest first")

    def __init__(self, conn, search_ids: Sequence[str], as_of: date, max_rows: int = MAX_ROWS) -> None:
        self.conn, self.search_ids, self.as_of, self.max_rows = conn, list(search_ids), as_of, max_rows
        self.calls = 0

    def __call__(self, origin: str | None = None, dest: str | None = None, date: str | None = None,
                 flex_days: int | str | None = 0, **ignored) -> str:
        """Arguments it does not take are ignored, as a typed tool API would."""
        self.calls += 1
        origin, dest, date = _clean(origin), _clean(dest), _clean(date)
        if not (origin and dest and date):
            return "error: origin, dest and date are all needed"
        day = parse_travel_date(str(date), self.as_of)
        if day is None:
            return "error: could not read the date"
        flex = max(0, min(_int(_clean(flex_days)) or 0, 7))
        options = offer_options(self.conn, self.search_ids, str(origin).upper(), str(dest).upper(), day, flex)
        if not options:
            return "no offers found"
        return "\n".join(offer_row(o) for o in options[: self.max_rows])


class RuleSearch:
    """search_rules(query, carrier=None): fare-rule passages, numbered."""

    description = ("search_rules(query, carrier=None): fare-rule passages for a question; carrier is a "
                   "two-letter airline code")

    def __init__(self, retriever: RuleRetriever, k: int = 4) -> None:
        self.retriever, self.k = retriever, k
        self.calls = 0

    def __call__(self, query: str = "", carrier: str | None = None, **ignored) -> str:
        self.calls += 1
        carrier = _clean(carrier)
        hits = top_passages(self.retriever, str(query), self.k, str(carrier).upper() if carrier else None)
        if not hits:
            return "no rules found"
        return "\n\n".join(f"[{n}] ({h.passage.title}; {', '.join(h.passage.carriers)})\n{h.passage.text}"
                           for n, h in enumerate(hits, start=1))
