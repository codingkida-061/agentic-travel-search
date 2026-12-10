"""Turn a pipeline `Answer` into the UI's `AskResponse` (frontend/src/api/types.ts), key for key.

Unknown facts stay null (`seats_left`). Arrival time and stops are not part of `FlightOption`; when an
offer store is at hand they are read from it, otherwise null.

For the B2B Portal assistant every price also says where it came from (`source`, `source_label`), and
supplier names follow the agent's `supplier.view` permission: without it each supplier in an answer is
"Option A", "Option B", ... in price order, the same label everywhere in that answer.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from string import ascii_uppercase

from prv.answer.compose import Answer, CalendarDay, Comparison, PriceEstimate
from prv.schema import FlightOption, SearchPlan

IST = timezone(timedelta(hours=5, minutes=30))
ESTIMATE_LABEL = "Estimate, not a bookable fare"

ASK_KEYS = ("id", "query", "status", "text", "plan", "best", "alternatives", "split", "rejected", "checks",
            "relaxations", "missed", "citations", "policy", "calendar", "clarify_options", "trace", "data_source",
            "demo_note", "comparison", "estimate", "search_link")
FLIGHT_KEYS = ("evidence_id", "airline", "flight_number", "supplier", "origin", "dest", "flight_date", "dep_time",
               "arr_time", "stops", "seats_left", "fare_per_pax", "currency", "baggage_kg", "refundable",
               "fare_family", "source", "source_label", "observed_at", "base_fare_per_pax")

Names = Callable[[str], str]


def _when(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo else moment.replace(tzinfo=IST)  # the logs record India time


def source_label(item: FlightOption | CalendarDay, now: datetime) -> str | None:
    """Where a price came from, in the words the agent sees."""
    source = item.source
    if source == "estimate":
        return ESTIMATE_LABEL
    if source == "portal_cache":
        if not item.observed_at:
            return "Portal cache"
        minutes = max(0, int((now - _when(item.observed_at)).total_seconds() // 60))
        return f"Portal cache, {minutes} min old"
    if source == "live":
        return "Live search"
    if source == "recorded":
        return f"Recorded on {item.observed_at[:10]} (not live)" if item.observed_at else "Recorded (not live)"
    return None


def _options(answer: Answer) -> list[FlightOption]:
    found = [*([answer.best] if answer.best else []), *answer.alternatives, *answer.split,
             *(r.option for r in answer.rejected)]
    if answer.comparison:
        found += answer.comparison.airlines
    return found


def supplier_labels(answer: Answer) -> dict[str, str]:
    """Each supplier in the answer, cheapest first, as "Option A", "Option B", ..."""
    cheapest: dict[str, int] = {}
    for option in _options(answer):
        cheapest[option.supplier] = min(cheapest.get(option.supplier, option.fare_per_pax), option.fare_per_pax)
    for group in (answer.comparison.same_flight if answer.comparison else []):
        for seller in group.sellers:
            cheapest[seller.supplier] = min(cheapest.get(seller.supplier, seller.fare_per_pax), seller.fare_per_pax)
    ordered = sorted(cheapest, key=lambda name: (cheapest[name], name))
    return {name: f"Option {ascii_uppercase[k] if k < 26 else k + 1}" for k, name in enumerate(ordered)}


class OfferDetails:
    """Arrival time and stops of stored offers, by offer_rowid."""

    def __init__(self, conn: sqlite3.Connection | None) -> None:
        self.conn = conn

    def __call__(self, segment_id: int) -> tuple[str | None, int | None]:
        if self.conn is None:
            return None, None
        row = self.conn.execute("SELECT arrival, stops FROM offers WHERE offer_rowid = ?", (segment_id,)).fetchone()
        if row is None:
            return None, None
        arrival = row[0][11:16] if row[0] and len(row[0]) >= 16 else None
        return arrival, row[1]


def _flight(option: FlightOption, details: OfferDetails, now: datetime, names: Names = str) -> dict:
    arrival, stops = details(option.segment_id)
    return {"evidence_id": option.evidence_id, "airline": option.airline, "flight_number": option.flight_number,
            "supplier": names(option.supplier), "origin": option.origin, "dest": option.dest,
            "flight_date": option.flight_date.isoformat(), "dep_time": option.dep_time, "arr_time": arrival,
            "stops": stops, "seats_left": option.seats_left, "fare_per_pax": option.fare_per_pax, "currency": "INR",
            "baggage_kg": option.baggage_kg, "refundable": option.refundable, "fare_family": option.fare_family,
            "source": option.source, "source_label": source_label(option, now), "observed_at": option.observed_at,
            "base_fare_per_pax": option.base_fare_per_pax}


def _comparison(comparison: Comparison | None, details: OfferDetails, now: datetime, names: Names) -> dict | None:
    if comparison is None:
        return None
    return {"airlines": [_flight(o, details, now, names) for o in comparison.airlines],
            "same_flight": [{"airline": g.airline, "flight_number": g.flight_number,
                             "flight_date": g.flight_date.isoformat(), "dep_time": g.dep_time,
                             "cabin": g.cabin,
                             "sellers": [{"supplier": names(s.supplier), "fare_per_pax": s.fare_per_pax,
                                          "cheapest": s.cheapest} for s in g.sellers]}
                            for g in comparison.same_flight]}


def _estimate(estimate: PriceEstimate | None) -> dict | None:
    if estimate is None:
        return None  # the pricing supplier stays out of the response
    return {"low": estimate.low, "typical": estimate.typical, "high": estimate.high, "samples": estimate.samples,
            "error_pct": estimate.error_pct, "label": ESTIMATE_LABEL}


def _plan(plan: SearchPlan | None, calendar: bool) -> dict | None:
    if plan is None:
        return None
    # the UI reads a calendar plan's date as the first day of its window
    shown = plan.date - timedelta(days=plan.date_flex_days) if calendar and plan.date else plan.date
    return {"type": "calendar" if calendar else plan.type.value, "origin": plan.origin, "dest": plan.dest,
            "date": shown.isoformat() if shown else None, "date_flex_days": plan.date_flex_days,
            "window_days": 2 * plan.date_flex_days + 1 if calendar else None, "pax": plan.pax.model_dump(),
            "max_price_per_pax": plan.max_price_per_pax, "baggage_kg": plan.baggage_kg, "airline": plan.airline,
            "sort": plan.sort, "question": plan.question}


def _policy(answer: Answer, can_see_supplier: bool) -> dict | None:
    if answer.policy is None:
        return None
    policy = answer.policy.model_dump()
    if not can_see_supplier:
        for passage in policy["passages"]:
            passage["supplier"] = "Fare rules"
    return policy


def to_ask_response(answer: Answer, answer_id: str, data_source: str, demo_note: str | None,
                    conn: sqlite3.Connection | None = None, can_see_supplier: bool = True,
                    now: datetime | None = None) -> dict:
    details = OfferDetails(conn)
    now = now or datetime.now(IST)
    labels = supplier_labels(answer)
    names: Names = str if can_see_supplier else (lambda name: labels.get(name, "Option"))
    calendar = answer.calendar
    return {
        "id": answer_id, "query": answer.query, "status": answer.status.value, "text": answer.text,
        "plan": _plan(answer.plan, calendar is not None),
        "best": _flight(answer.best, details, now, names) if answer.best else None,
        "alternatives": [_flight(o, details, now, names) for o in answer.alternatives],
        "split": [_flight(o, details, now, names) for o in answer.split],
        "rejected": [{"option": _flight(r.option, details, now, names), "failed": [c.model_dump() for c in r.failed]}
                     for r in answer.rejected],
        "checks": [c.model_dump() for c in answer.checks], "relaxations": answer.relaxations,
        "missed": answer.missed, "citations": answer.citations,
        "policy": _policy(answer, can_see_supplier),
        "calendar": None if calendar is None else {
            "days": [{"date": d.date.isoformat(), "probed": d.probed, "price": d.price, "source": d.source,
                      "source_label": source_label(d, now), "low": d.low, "high": d.high} for d in calendar.days],
            "best_date": calendar.best_date, "probes_used": calendar.probes_used,
            "probe_budget": calendar.probe_budget, "strategy": calendar.strategy},
        "clarify_options": answer.clarify_options,
        "trace": [s.model_dump() for s in answer.trace],
        "data_source": data_source, "demo_note": demo_note,
        "comparison": _comparison(answer.comparison, details, now, names),
        "estimate": _estimate(answer.estimate),
        "search_link": answer.search_link,
    }
