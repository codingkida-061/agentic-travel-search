"""Reflector: the relaxation ladder tried when no candidate satisfies the plan.

Rungs go from the least to the most disruptive change, and each changes ONE thing from the plan the
agent asked for (they do not pile up):

    date +-1 day -> date +-2 days -> nearby airport (destination first, then origin)
    -> any airline -> split the group across 2 flights -> abstain

The budget and the baggage requirement are never relaxed: they are what the customer pays and carries.
Date and nearby-airport rungs need a new search; at most MAX_SEARCH_RELAXATIONS of them run. The
airline rung re-verifies the first search's candidates (the fare tool never filters by airline), and
the split rung reuses them too.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from prv import REFERENCE_DIR
from prv.schema import FlightOption, SearchPlan
from prv.verify.constraints import check_flight

MAX_SEARCH_RELAXATIONS = 3
MAX_SPLIT_FLIGHTS = 2


@dataclass(frozen=True)
class Relaxation:
    name: str                 # date_1 | date_2 | nearby | airline | split
    description: str          # said to the agent: "the date moved by up to 1 day"
    plan: SearchPlan | None   # the plan to verify; None for split (the original plan, split)
    needs_search: bool


@dataclass(frozen=True)
class SplitLeg:
    option: FlightOption
    seats: int


@lru_cache(maxsize=1)
def load_nearby(path: Path = REFERENCE_DIR / "nearby_airports.json") -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def ladder(plan: SearchPlan, nearby: dict[str, list[str]]) -> list[Relaxation]:
    """The rungs that can change something for this plan, in order."""
    rungs: list[Relaxation] = []
    for days in (1, 2):
        if plan.date_flex_days < days:
            unit = "day" if days == 1 else "days"
            rungs.append(Relaxation(f"date_{days}", f"the date moved by up to {days} {unit}",
                                    plan.model_copy(update={"date_flex_days": days}), True))
    for field, code in (("dest", plan.dest), ("origin", plan.origin)):
        for alternative in nearby.get(code or "", []):
            rungs.append(Relaxation("nearby", f"{alternative} instead of {code}",
                                    plan.model_copy(update={field: alternative}), True))
    if plan.airline:
        rungs.append(Relaxation("airline", f"any airline instead of {plan.airline} only",
                                plan.model_copy(update={"airline": None}), False))
    if plan.pax.seats > 1:
        rungs.append(Relaxation("split", f"the group split across {MAX_SPLIT_FLIGHTS} flights", None, False))
    return rungs


def _fails_only_on_seats(plan: SearchPlan, option: FlightOption) -> bool:
    return all(check.passed for check in check_flight(plan, option) if check.name != "seats")


def split_party(plan: SearchPlan, candidates: Iterable[FlightOption]) -> list[SplitLeg] | None:
    """The cheapest way to seat the whole party on two flights that meet every other constraint.

    Only flights with a stated seat count can take part: an offer priced for the whole party cannot be
    split. None when one traveller, or no two flights have enough seats between them."""
    need = plan.pax.seats
    if need < 2:
        return None
    usable = sorted((o for o in candidates if o.seats_left and _fails_only_on_seats(plan, o)),
                    key=lambda o: (o.fare_per_pax, o.segment_id))
    best: tuple[int, list[SplitLeg]] | None = None
    for first, second in combinations(usable, MAX_SPLIT_FLIGHTS):  # first is never dearer than second
        on_first = min(first.seats_left, need - 1)
        on_second = need - on_first
        if on_second > second.seats_left:
            continue
        cost = on_first * first.fare_per_pax + on_second * second.fare_per_pax
        if best is None or cost < best[0]:
            best = (cost, [SplitLeg(first, on_first), SplitLeg(second, on_second)])
    return best[1] if best else None
