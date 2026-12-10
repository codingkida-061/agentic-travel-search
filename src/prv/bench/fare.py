"""Constrained-fare benchmark generator.

Each item starts from a real flight in the world, builds constraints that flight satisfies, and
optionally breaks one constraint so no flight can satisfy it. The gold answer is computed by the
oracle: the same fare search + hard-constraint verifier, run on the TRUE plan.

    uv run python -m prv.bench.fare --world data/world.db --n 400 --out data/bench/fare.jsonl
"""

from __future__ import annotations

import argparse
import math
import random
import sqlite3
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

from prv.bench.items import BenchItem, write_jsonl
from prv.normalize.dates import MONTHS, to_gds
from prv.schema import FlightOption, Pax, PlanType, SearchPlan
from prv.tools.fare_search import all_flights, search_for_plan
from prv.verify.constraints import best_option, valid_options
from prv.world.store import airport_city, open_world, world_as_of

BAGGAGE_STEPS = (15, 20, 25, 30, 35)
UNSAT_KINDS = ("baggage", "price", "seats", "airline")

Renderer = Callable[[SearchPlan, str, str], str]


def _k(amount: int) -> str:
    return f"{amount / 1000:g}k"


def _count(n: int, words: tuple[str, str]) -> str:
    """'1 seat', '2 seats': most real searches are for one adult, so singulars matter."""
    return f"{n} {words[0] if n == 1 else words[1]}"


def _party(p: SearchPlan, seats_words: tuple[str, str], children: tuple[str, str], joiner: str) -> str:
    """'5 pax' for an all-adult party; with children the split is spelled out ('4 adults 1 kid'),
    since a bare seat count cannot tell the parser how many of them are children."""
    if not p.pax.chd:
        return _count(p.pax.seats, seats_words)
    return f"{_count(p.pax.adt, ('adult', 'adults'))}{joiner}{_count(p.pax.chd, children)}"


def _gds_a(p: SearchPlan, _co: str, _cd: str) -> str:
    parts = [f"{p.origin}-{p.dest}", to_gds(p.date), f"{p.pax.adt}ADT"]
    if p.pax.chd:
        parts.append(f"{p.pax.chd}CHD")
    if p.date_flex_days:
        parts.append(f"+/-{p.date_flex_days}D")
    if p.baggage_kg:
        parts.append(f"{p.baggage_kg}KG")
    if p.max_price_per_pax:
        parts.append(f"MAX {_k(p.max_price_per_pax).upper()}")
    if p.airline:
        parts.append(f"{p.airline} ONLY")
    parts.append("CHEAPEST")
    return " ".join(parts)


def _gds_b(p: SearchPlan, _co: str, _cd: str) -> str:
    # Real GDS habit: city pair glued together (DELDXB). Harder for regex parsers on purpose.
    parts = [to_gds(p.date), f"{p.origin}{p.dest}", f"{p.pax.adt}ADT"]
    if p.pax.chd:
        parts.append(f"{p.pax.chd}CHD")
    parts.append("LOWEST")
    if p.baggage_kg:
        parts.append(f"BAG {p.baggage_kg}K")
    if p.max_price_per_pax:
        parts.append(f"BUDGET {p.max_price_per_pax}")
    if p.airline:
        parts.append(f"/{p.airline}")
    if p.date_flex_days:
        parts.append(f"FLEX{p.date_flex_days}")
    return " ".join(parts)


def _loose_a(p: SearchPlan, _co: str, _cd: str) -> str:
    parts = [p.origin.lower(), p.dest.lower(), f"{p.date.day} {MONTHS[p.date.month - 1].lower()}",
             _party(p, ("pax", "pax"), ("kid", "kids"), " ")]
    if p.baggage_kg:
        parts.append(f"{p.baggage_kg}kg")
    if p.max_price_per_pax:
        parts.append(f"under {_k(p.max_price_per_pax)}")
    if p.airline:
        parts.append(f"{p.airline.lower()} only")
    if p.date_flex_days:
        parts.append(f"flexible {p.date_flex_days}")
    parts.append("cheapest")
    return " ".join(parts)


def _loose_b(p: SearchPlan, _co: str, _cd: str) -> str:
    text = f"need {_party(p, ('seat', 'seats'), ('kid', 'kids'), ' + ')} {p.origin.lower()} to {p.dest.lower()} on {p.date.day}/{p.date.month}"
    if p.baggage_kg:
        text += f" with {p.baggage_kg} kg bag"
    if p.max_price_per_pax:
        text += f" budget {p.max_price_per_pax}"
    if p.airline:
        text += f" {p.airline} only"
    if p.date_flex_days:
        text += f" +-{p.date_flex_days} days ok"
    return text + " lowest pls"


def _plain_a(p: SearchPlan, co: str, cd: str) -> str:
    who = _count(p.pax.adt, ("adult", "adults")) + (
        f" and {_count(p.pax.chd, ('child', 'children'))}" if p.pax.chd else "")
    text = f"Find the cheapest flight from {co} to {cd} on {p.date.day} {p.date:%B} for {who}"
    if p.baggage_kg:
        text += f" with at least {p.baggage_kg} kg baggage"
    if p.max_price_per_pax:
        text += f" under ₹{p.max_price_per_pax} per person"
    if p.airline:
        text += f" on {p.airline}"
    if p.date_flex_days:
        text += f"; the date can move by {p.date_flex_days} days"
    return text + "."


def _plain_b(p: SearchPlan, co: str, cd: str) -> str:
    # "around" promises date flexibility, so an exact-date plan says "on".
    when = "around" if p.date_flex_days else "on"
    who = _party(p, ("person", "people"), ("child", "children"), " and ")
    text = f"Please suggest the lowest fare {co} to {cd} {when} {p.date.day} {p.date:%B} for {who}"
    if p.baggage_kg:
        text += f", {p.baggage_kg} kg check-in needed"
    if p.max_price_per_pax:
        text += f", budget ₹{p.max_price_per_pax} each"
    if p.airline:
        text += f", only {p.airline}"
    if p.date_flex_days:
        text += f", ±{p.date_flex_days} days is fine"
    return text + "."


TEMPLATES: dict[str, list[tuple[str, Renderer]]] = {
    "gds": [("gds_a", _gds_a), ("gds_b", _gds_b)],
    "loose": [("loose_a", _loose_a), ("loose_b", _loose_b)],
    "plain": [("plain_a", _plain_a), ("plain_b", _plain_b)],
}


def _plan_around(target: FlightOption, as_of, rng: random.Random) -> SearchPlan:
    """Constraints the target flight satisfies."""
    flex = rng.choice((0, 0, 0, 1, 2))
    shift = rng.randint(-flex, flex) if flex else 0
    day = max(target.flight_date + timedelta(days=shift), as_of + timedelta(days=1))
    seats = min(target.seats_left, 6)
    adt = rng.randint(1, seats)
    chd = 1 if adt < seats and rng.random() < 0.2 else 0
    baggage = rng.choice([b for b in BAGGAGE_STEPS if b <= target.baggage_kg]) if rng.random() < 0.5 else None
    budget = (math.ceil(target.fare_per_pax * rng.uniform(1.0, 1.25) / 500) * 500
              if rng.random() < 0.5 else None)
    return SearchPlan(
        type=PlanType.FARE, origin=target.origin, dest=target.dest, date=day, date_flex_days=flex,
        pax=Pax(adt=adt, chd=chd), baggage_kg=baggage, max_price_per_pax=budget,
        airline=target.airline if rng.random() < 0.2 else None,
    )


def _break_one(plan: SearchPlan, window: list[FlightOption], airlines: list[str],
               rng: random.Random) -> SearchPlan | None:
    """Tighten one constraint beyond what any flight in the window offers."""
    kinds = list(UNSAT_KINDS)
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "baggage":
            return plan.model_copy(update={"baggage_kg": max(o.baggage_kg for o in window) + 5})
        if kind == "price":
            cap = (min(o.fare_per_pax for o in window) * 7 // 10) // 500 * 500
            if cap >= 500:
                return plan.model_copy(update={"max_price_per_pax": cap})
        if kind == "seats":
            need = max(o.seats_left for o in window) + 1
            if need <= 9:
                return plan.model_copy(update={"pax": Pax(adt=need)})
        if kind == "airline":
            absent = sorted(set(airlines) - {o.airline for o in window})
            if absent:
                return plan.model_copy(update={"airline": rng.choice(absent)})
    return None


def sample_fare_items(conn: sqlite3.Connection, n: int, seed: int = 13, unsat_share: float = 0.2,
                      styles: tuple[str, ...] = ("gds", "loose", "plain")) -> list[BenchItem]:
    rng = random.Random(seed)
    as_of = world_as_of(conn)
    flights = all_flights(conn)
    with_seats = [f for f in flights if f.seats_left > 0]
    airlines = sorted({f.airline for f in flights})
    items: list[BenchItem] = []
    attempts = 0
    while len(items) < n and attempts < n * 50:
        attempts += 1
        target = rng.choice(with_seats)
        plan = _plan_around(target, as_of, rng)
        want_unsat = rng.random() < unsat_share
        if want_unsat:
            window = search_for_plan(conn, plan)
            plan = _break_one(plan, window, airlines, rng)
            if plan is None:
                continue
        candidates = search_for_plan(conn, plan)
        valid = valid_options(plan, candidates)
        if bool(valid) == want_unsat:
            continue
        best = best_option(plan, candidates)
        style = rng.choice(styles)
        template, render = rng.choice(TEMPLATES[style])
        query = render(plan, airport_city(conn, plan.origin), airport_city(conn, plan.dest))
        items.append(BenchItem(
            item_id=f"fare-{seed}-{len(items):05d}", problem_type="fare", style=style, template=template,
            query=query, plan=plan.model_dump(mode="json"), satisfiable=not want_unsat,
            gold_valid_ids=[o.segment_id for o in valid], gold_best_id=best.segment_id if best else None,
            gold_best_price=best.fare_per_pax if best else None, context={"track": "simulated"},
        ))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate constrained-fare benchmark items")
    parser.add_argument("--world", type=Path, default=Path("data/world.db"))
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--unsat-share", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("data/bench/fare.jsonl"))
    args = parser.parse_args()
    conn = open_world(args.world)
    items = sample_fare_items(conn, args.n, args.seed, args.unsat_share)
    write_jsonl(items, args.out)
    print(f"wrote {len(items)} items to {args.out}")


if __name__ == "__main__":
    main()
