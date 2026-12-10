"""Answer composer: fixed templates, so every number in an answer is copied from the plan or the evidence.

The shape follows the UI's response contract (frontend/src/api/types.ts, `AskResponse`). Facts the
supplier did not state are said to be unknown ("checked baggage not stated"), never filled in.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from prv.reflect.ladder import Relaxation, SplitLeg
from prv.schema import ConstraintCheck, FlightOption, PlanType, SearchPlan
from prv.verify.constraints import check_flight

MAX_ALTERNATIVES = 3
MAX_REJECTED = 5
CLARIFY_EXAMPLES = ["DEL-DXB 12OCT 2ADT CHEAPEST", "del bom 3 nov 1 pax 20kg under 8k",
                    "EK saver canx fee before dep?"]


class AnswerStatus(str, Enum):
    OK = "ok"
    RELAXED = "relaxed"
    ABSTAIN = "abstain"
    UNSUPPORTED = "unsupported"
    CLARIFY = "clarify"


class RejectedOption(BaseModel):
    option: FlightOption
    failed: list[ConstraintCheck]


class PolicyPassage(BaseModel):
    chunk_id: str
    supplier: str
    text: str
    highlight: str | None  # the quoted sentence, when this passage holds it


class PolicyAnswer(BaseModel):
    answer: str
    value: str | None
    passages: list[PolicyPassage]
    grounded: bool


class CalendarDay(BaseModel):
    date: date
    probed: bool
    price: int | None  # cheapest valid fare that day; None = not probed, or probed and nothing valid
    # portal assistant: where the day's price came from; an estimate also carries its range
    source: Literal["portal_cache", "recorded", "estimate"] | None = None
    observed_at: str | None = None
    low: int | None = None
    high: int | None = None


class CalendarResult(BaseModel):
    days: list[CalendarDay]
    best_date: str | None
    probes_used: int
    probe_budget: int
    strategy: str


class TraceStep(BaseModel):
    node: str
    attempt: int
    summary: str
    ms: float


class Seller(BaseModel):
    supplier: str
    fare_per_pax: int
    cheapest: bool


class SameFlight(BaseModel):
    """One flight sold by two or more suppliers, cheapest seller first."""

    airline: str
    flight_number: str
    flight_date: date
    dep_time: str | None
    sellers: list[Seller]
    cabin: str | None = None  # sellers are compared within one cabin only


class Comparison(BaseModel):
    airlines: list[FlightOption]  # the cheapest verified option of each airline, cheapest first
    same_flight: list[SameFlight]


class PriceEstimate(BaseModel):
    """A predicted price range from the recorded month, never a bookable fare."""

    low: int
    typical: int
    high: int
    samples: int
    error_pct: float | None  # mean absolute % error when backtested on the last week; None = not measured
    supplier: str  # whose markup prices it; never shown without supplier.view


class Answer(BaseModel):
    query: str
    status: AnswerStatus
    text: str
    asked: SearchPlan | None = None  # the plan as read from the query
    plan: SearchPlan | None = None   # the plan finally verified (differs after a relaxation)
    best: FlightOption | None = None
    alternatives: list[FlightOption] = Field(default_factory=list)
    split: list[FlightOption] = Field(default_factory=list)
    rejected: list[RejectedOption] = Field(default_factory=list)
    checks: list[ConstraintCheck] = Field(default_factory=list)
    relaxations: list[str] = Field(default_factory=list)
    missed: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    calendar: CalendarResult | None = None
    policy: PolicyAnswer | None = None
    clarify_options: list[str] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    data_source: str = "live"
    comparison: Comparison | None = None
    estimate: PriceEstimate | None = None
    search_link: str | None = None  # the portal's own search results page for this request


def _day(value: date) -> str:
    return f"{value.day} {value:%b %Y}"


def _rupees(amount: int) -> str:
    return f"₹{amount:,}"


def _travellers(n: int) -> str:
    return f"{n} traveller" if n == 1 else f"{n} travellers"


def _flight(option: FlightOption) -> str:
    when = _day(option.flight_date) + (f" at {option.dep_time}" if option.dep_time else "")
    return f"{option.airline} {option.flight_number} on {when}"


def _facts(option: FlightOption) -> str:
    baggage = (f"{option.baggage_kg} kg checked baggage" if option.baggage_kg is not None
               else "checked baggage not stated")
    seats = f"{option.seats_left} seats left" if option.seats_left is not None else "seat count not stated"
    return f"{baggage}; {seats}"


def _offer_line(option: FlightOption, seats: int) -> str:
    return (f"{_flight(option)}: {_rupees(option.fare_per_pax)} per person, "
            f"{_rupees(option.fare_per_pax * seats)} for {_travellers(seats)}; {_facts(option)}. "
            f"[{option.evidence_id}]")


def _relaxed_prefix(relaxation: Relaxation | None) -> str:
    return f"Nothing matched every condition as asked. With {relaxation.description}: " if relaxation else ""


def _rejected(plan: SearchPlan, options: list[FlightOption]) -> list[RejectedOption]:
    out = []
    for option in options:
        failed = [check for check in check_flight(plan, option) if not check.passed]
        if failed:
            out.append(RejectedOption(option=option, failed=failed))
    return out


def _distinct_after(best: FlightOption, valid: list[FlightOption]) -> list[FlightOption]:
    seen = {(best.flight_number, best.flight_date)}
    out = []
    for option in valid:
        key = (option.flight_number, option.flight_date)
        if key not in seen:
            seen.add(key)
            out.append(option)
        if len(out) == MAX_ALTERNATIVES:
            break
    return out


def compose_found(query: str, plan: SearchPlan, final_plan: SearchPlan, best: FlightOption,
                  valid: list[FlightOption], candidates: list[FlightOption], relaxation: Relaxation | None,
                  trace: list[TraceStep], comparison: Comparison | None = None) -> Answer:
    """`plan` is what was asked, `final_plan` what was verified (they differ after a relaxation)."""
    cheaper = [o for o in candidates if o.fare_per_pax < best.fare_per_pax]
    return Answer(comparison=comparison,
        query=query, status=AnswerStatus.RELAXED if relaxation else AnswerStatus.OK,
        text=_relaxed_prefix(relaxation) + _offer_line(best, final_plan.pax.seats),
        asked=plan, plan=final_plan, best=best, alternatives=_distinct_after(best, valid),
        rejected=_rejected(final_plan, cheaper)[:MAX_REJECTED], checks=check_flight(final_plan, best),
        relaxations=[relaxation.description] if relaxation else [], citations=[best.evidence_id], trace=trace,
    )


def compose_split(query: str, plan: SearchPlan, legs: list[SplitLeg], relaxation: Relaxation,
                  trace: list[TraceStep]) -> Answer:
    parts = [f"{leg.seats} on {_flight(leg.option)} ({_rupees(leg.option.fare_per_pax)} per person, "
             f"{_rupees(leg.seats * leg.option.fare_per_pax)}) [{leg.option.evidence_id}]" for leg in legs]
    total = sum(leg.seats * leg.option.fare_per_pax for leg in legs)
    return Answer(
        query=query, status=AnswerStatus.RELAXED,
        text=_relaxed_prefix(relaxation) + " and ".join(parts) + f": {_rupees(total)} in total.",
        asked=plan, plan=plan, split=[leg.option for leg in legs], relaxations=[relaxation.description],
        citations=[leg.option.evidence_id for leg in legs], trace=trace,
    )


def _closest(plan: SearchPlan, candidates: list[FlightOption]) -> list[RejectedOption]:
    """Candidates by how few constraints they miss, then by fare."""
    rejected = _rejected(plan, candidates)
    return sorted(rejected, key=lambda r: (len(r.failed), r.option.fare_per_pax, r.option.segment_id))


def compose_abstain(query: str, plan: SearchPlan, candidates: list[FlightOption], tried: list[str],
                    trace: list[TraceStep]) -> Answer:
    if not candidates:
        when = _day(plan.date) + (f" (±{plan.date_flex_days} days)" if plan.date_flex_days else "")
        return Answer(query=query, status=AnswerStatus.ABSTAIN, asked=plan, plan=plan, trace=trace,
                      text=f"No flights found for {plan.origin}-{plan.dest} on {when}.")
    closest = _closest(plan, candidates)
    near = closest[0]
    misses = ", ".join(f"{check.name} needs {check.expected}, has {check.actual}" for check in near.failed)
    text = (f"No flight meets every condition. Closest: {_flight(near.option)}, "
            f"{_rupees(near.option.fare_per_pax)} per person, but {misses}. [{near.option.evidence_id}]")
    if tried:
        text += f" Also tried: {'; '.join(tried)}."
    return Answer(query=query, status=AnswerStatus.ABSTAIN, text=text, asked=plan, plan=plan,
                  rejected=closest[:MAX_REJECTED], missed=[check.name for check in near.failed],
                  citations=[near.option.evidence_id], trace=trace)


def compose_calendar(query: str, plan: SearchPlan, best: FlightOption | None, valid: list[FlightOption],
                     probed: list[FlightOption], calendar: CalendarResult, trace: list[TraceStep],
                     comparison: Comparison | None = None) -> Answer:
    if best is None:
        answer = compose_abstain(query, plan, probed, [], trace)
        return answer.model_copy(update={"calendar": calendar})
    answer = compose_found(query, plan, plan, best, valid, probed, None, trace, comparison)
    days = sum(day.probed for day in calendar.days)
    note = f" Searched {days} of {len(calendar.days)} days ({calendar.strategy})."
    return answer.model_copy(update={"calendar": calendar, "text": answer.text + note})


def compose_policy(query: str, plan: SearchPlan, result, trace: list[TraceStep]) -> Answer:
    """`result` is a prv.answer.policy.PolicyResult; the text is the answerer's template."""
    grounded = result.status == "answered"
    quote = (result.quote or "").upper()
    passages = [PolicyPassage(chunk_id=p.passage_id, supplier=p.source, text=p.text,
                              highlight=result.quote if grounded and quote and quote in p.text.upper() else None)
                for p in result.passages]
    cited = [f"rule:{result.grounding.passage_id}"] if grounded else []
    value = (result.amount if result.label == "amount" else result.label) if grounded else None
    return Answer(query=query, status=AnswerStatus.OK if grounded else AnswerStatus.ABSTAIN, text=result.text,
                  asked=plan, plan=plan, citations=cited, trace=trace,
                  policy=PolicyAnswer(answer=result.text, value=value, passages=passages, grounded=grounded))


def compose_unsupported(query: str, plan: SearchPlan, trace: list[TraceStep]) -> Answer:
    what = {PlanType.POLICY: "Fare-rule and policy questions",
            PlanType.PERSONALISED: "Agency recommendations"}.get(plan.type, "This kind of question")
    return Answer(query=query, status=AnswerStatus.UNSUPPORTED, asked=plan, plan=plan, trace=trace,
                  text=f"{what} are not supported yet.")


def compose_clarify(query: str, trace: list[TraceStep]) -> Answer:
    return Answer(query=query, status=AnswerStatus.CLARIFY, trace=trace, clarify_options=CLARIFY_EXAMPLES,
                  text="I could not find a route and a date in that. For example: DEL-DXB 12OCT 2ADT CHEAPEST.")
