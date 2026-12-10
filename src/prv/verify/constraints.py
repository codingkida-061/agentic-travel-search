"""Hard-constraint verifier: checks every constraint of a plan against a candidate flight.

A fact the source did not state never satisfies a constraint on it: unknown baggage fails a baggage
constraint. An unknown seat count passes only when the supplier priced the offer for at least the
party's seats, because a supplier only returns offers it can sell to the party it was asked about.
"""

from __future__ import annotations

from collections.abc import Iterable

from prv.schema import ConstraintCheck, FlightOption, SearchPlan


def check_flight(plan: SearchPlan, option: FlightOption) -> list[ConstraintCheck]:
    """One ConstraintCheck per constraint the plan actually sets."""
    checks = [
        ConstraintCheck(
            name="route", passed=(option.origin, option.dest) == (plan.origin, plan.dest),
            expected=f"{plan.origin}-{plan.dest}", actual=f"{option.origin}-{option.dest}",
        ),
        ConstraintCheck(
            name="date", passed=abs((option.flight_date - plan.date).days) <= plan.date_flex_days,
            expected=f"{plan.date} ±{plan.date_flex_days}d", actual=str(option.flight_date),
        ),
        _seats_check(plan, option),
    ]
    if plan.max_price_per_pax is not None:
        checks.append(ConstraintCheck(
            name="price", passed=option.fare_per_pax <= plan.max_price_per_pax,
            expected=f"<= {plan.max_price_per_pax}", actual=str(option.fare_per_pax),
        ))
    if plan.baggage_kg is not None:
        checks.append(ConstraintCheck(
            name="baggage", passed=option.baggage_kg is not None and option.baggage_kg >= plan.baggage_kg,
            expected=f">= {plan.baggage_kg}kg",
            actual=f"{option.baggage_kg}kg" if option.baggage_kg is not None else "unknown",
        ))
    if plan.airline is not None:
        checks.append(ConstraintCheck(
            name="airline", passed=option.airline == plan.airline,
            expected=plan.airline, actual=option.airline,
        ))
    return checks


def _seats_check(plan: SearchPlan, option: FlightOption) -> ConstraintCheck:
    need = plan.pax.seats
    if option.seats_left is not None:
        return ConstraintCheck(name="seats", passed=option.seats_left >= need, expected=f">= {need}",
                               actual=str(option.seats_left))
    priced = option.priced_for_seats
    return ConstraintCheck(name="seats", passed=priced is not None and priced >= need, expected=f">= {need}",
                           actual=f"unknown, priced for {priced}" if priced is not None else "unknown")


def satisfies(plan: SearchPlan, option: FlightOption) -> bool:
    return all(check.passed for check in check_flight(plan, option))


def failed_constraints(plan: SearchPlan, option: FlightOption) -> list[str]:
    return [check.name for check in check_flight(plan, option) if not check.passed]


def valid_options(plan: SearchPlan, options: Iterable[FlightOption]) -> list[FlightOption]:
    return [option for option in options if satisfies(plan, option)]


def _departure_minutes(dep_time: str | None) -> int:
    """Minutes after midnight for "H:MM"/"HH:MM[:SS]"; unknown or malformed times sort last."""
    try:
        hours, minutes = dep_time.split(":")[:2]
        return int(hours) * 60 + int(minutes)
    except (AttributeError, ValueError):
        return 24 * 60


def best_option(plan: SearchPlan, options: Iterable[FlightOption]) -> FlightOption | None:
    """The best option that satisfies every constraint, by the plan's sort order. None if none do."""
    valid = valid_options(plan, options)
    if not valid:
        return None
    if plan.sort == "departure":
        return min(valid, key=lambda o: (o.flight_date, _departure_minutes(o.dep_time), o.fare_per_pax,
                                         o.segment_id))
    return min(valid, key=lambda o: (o.fare_per_pax, o.flight_date, o.segment_id))
