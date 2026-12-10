"""Real constrained-fare benchmark track: logged agent searches over replayed supplier offers.

Each item starts from one clean, one-way, adults-only search in the portal log. Its route, date and
party are kept as the agent searched them; baggage, budget and airline constraints are added around
one of the search's own offers (the target), and one constraint may be tightened beyond every offer so
the item is unsatisfiable. The gold answer is the oracle: the offer search + verifier run on the TRUE
plan over that search's own offers only (one snapshot), recorded in `context`.

Why only one-way adults-only searches: a plan's per-person budget is the adult fare, which is
unambiguous only without children or infants, and SearchPlan has no return leg. Mixed parties and
return trips stay on the simulated track. Seats cannot be tightened on this track, because offers are
priced only for the party that was searched.

    uv run python -m prv.bench.real_fare --offers data/interim/offers.db --n 600 --out data/bench/real_fare.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
from collections.abc import Collection
from datetime import date
from pathlib import Path

from prv.bench.fare import BAGGAGE_STEPS, TEMPLATES
from prv.bench.items import BenchItem, write_jsonl
from prv.normalize.airports import AirportResolver, default_resolver
from prv.schema import FlightOption, Pax, PlanType, SearchPlan
from prv.tools.offer_search import offer_airlines, offer_airports, offer_options, open_offers
from prv.verify.constraints import best_option, valid_options

UNSAT_KINDS = ("baggage", "price", "airline")
MAX_ADULTS = 9
_PLAIN_NAME = re.compile(r"[a-z]+(?: [a-z]+)*")  # "kuala lumpur", not "ferno (va)"

_ELIGIBLE_SQL = """
    SELECT s.search_id, s.ts, s.origin, s.destination, s.departure_date, s.adult
    FROM searches s
    WHERE s.clean = 1 AND s.trip_type = 'ONEWAY' AND s.children = 0 AND s.infants = 0
      AND s.adult BETWEEN 1 AND ? AND s.departure_date IS NOT NULL
      AND EXISTS (SELECT 1 FROM offers o WHERE o.search_id = s.search_id AND o.bound = 0
                  AND o.currency = 'INR' AND o.price_adt IS NOT NULL
                  AND o.origin = s.origin AND o.destination = s.destination
                  AND o.departure_date = s.departure_date)
    ORDER BY s.search_id
"""


def eligible_searches(conn: sqlite3.Connection, resolver: AirportResolver | None = None) -> list[sqlite3.Row]:
    """Clean one-way adults-only searches with at least one usable offer, on airports the reference list
    knows (a code it does not know, such as LMU, cannot be read by any planner)."""
    resolver = resolver or default_resolver()
    rows = conn.execute(_ELIGIBLE_SQL, (MAX_ADULTS,)).fetchall()
    return [row for row in rows if resolver.is_code(row["origin"]) and resolver.is_code(row["destination"])]


def place_name(resolver: AirportResolver, code: str, allowed: Collection[str]) -> str:
    """The city name when it is a plain name that reads back as this airport (Delhi -> DEL), else the code
    itself (Gatwick stays LGW, because "London" reads as LHR; Malpensa stays MXP, not "Ferno (Va)")."""
    city = resolver.city_of(code)
    if city and _PLAIN_NAME.fullmatch(city) and resolver.to_code(city, allowed) == code:
        return city.title()
    return code


def _plan_around(row: sqlite3.Row, target: FlightOption, airlines: set[str], rng: random.Random) -> SearchPlan:
    """The logged search plus constraints the target offer satisfies."""
    steps = [b for b in BAGGAGE_STEPS if target.baggage_kg is not None and b <= target.baggage_kg]
    baggage = rng.choice(steps) if steps and rng.random() < 0.5 else None
    budget = (math.ceil(target.fare_per_pax * rng.uniform(1.0, 1.25) / 500) * 500
              if rng.random() < 0.5 else None)
    airline = target.airline if target.airline in airlines and rng.random() < 0.2 else None
    return SearchPlan(
        type=PlanType.FARE, origin=row["origin"], dest=row["destination"],
        date=date.fromisoformat(row["departure_date"]), pax=Pax(adt=row["adult"]),
        baggage_kg=baggage, max_price_per_pax=budget, airline=airline,
    )


def _break_one(plan: SearchPlan, window: list[FlightOption], airlines: list[str],
               rng: random.Random) -> SearchPlan | None:
    """Tighten one constraint beyond what any offer of the search gives."""
    kinds = list(UNSAT_KINDS)
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "baggage":
            known = [o.baggage_kg for o in window if o.baggage_kg is not None]
            if known:  # a stated weight to beat; never "unsatisfiable" only because weights are unknown
                return plan.model_copy(update={"baggage_kg": max(known) + 5})
        if kind == "price":
            cap = (min(o.fare_per_pax for o in window) * 7 // 10) // 500 * 500
            if cap >= 500:
                return plan.model_copy(update={"max_price_per_pax": cap})
        if kind == "airline":
            absent = sorted(set(airlines) - {o.airline for o in window})
            if absent:
                return plan.model_copy(update={"airline": rng.choice(absent)})
    return None


def sample_real_fare_items(conn: sqlite3.Connection, n: int, seed: int = 17, unsat_share: float = 0.2,
                           styles: tuple[str, ...] = ("gds", "loose", "plain")) -> list[BenchItem]:
    rng = random.Random(seed)
    resolver = default_resolver()
    searches = eligible_searches(conn, resolver)
    served = offer_airports(conn)
    airlines = sorted(code for code in offer_airlines(conn) if len(code) == 2)
    airline_set = set(airlines)
    items: list[BenchItem] = []
    seen: set[tuple[str, str]] = set()
    attempts = 0
    while len(items) < n and attempts < n * 50:
        attempts += 1
        row = rng.choice(searches)
        day = date.fromisoformat(row["departure_date"])
        window = offer_options(conn, [row["search_id"]], row["origin"], row["destination"], day)
        plan = _plan_around(row, rng.choice(window), airline_set, rng)
        want_unsat = rng.random() < unsat_share
        if want_unsat:
            plan = _break_one(plan, window, airlines, rng)
            if plan is None:
                continue
        valid = valid_options(plan, window)
        if bool(valid) == want_unsat:
            continue
        key = (row["search_id"], plan.model_dump_json())
        if key in seen:
            continue
        seen.add(key)
        best = best_option(plan, window)
        style = rng.choice(styles)
        template, render = rng.choice(TEMPLATES[style])
        query = render(plan, place_name(resolver, plan.origin, served), place_name(resolver, plan.dest, served))
        items.append(BenchItem(
            item_id=f"real-fare-{seed}-{len(items):05d}", problem_type="fare", style=style, template=template,
            query=query, plan=plan.model_dump(mode="json"), satisfiable=not want_unsat,
            gold_valid_ids=[o.segment_id for o in valid], gold_best_id=best.segment_id if best else None,
            gold_best_price=best.fare_per_pax if best else None,
            context={"track": "real", "search_ids": [row["search_id"]], "as_of": row["ts"][:10]},
        ))
    return items


def store_meta(conn: sqlite3.Connection) -> dict:
    """The store's build facts, written next to the items: gold ids are offer_rowids of this build."""
    return {key: value for key, value in conn.execute("SELECT key, value FROM meta")
            if key in {"schema_version", "built_at", "searches", "searches_clean", "offers"}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the real constrained-fare benchmark track")
    parser.add_argument("--offers", type=Path, default=Path("data/interim/offers.db"))
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--unsat-share", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("data/bench/real_fare.jsonl"))
    args = parser.parse_args()
    conn = open_offers(args.offers)
    items = sample_real_fare_items(conn, args.n, args.seed, args.unsat_share)
    write_jsonl(items, args.out)
    meta = {"store": store_meta(conn), "items": len(items),
            "searches_used": len({i.context["search_ids"][0] for i in items}),
            "unsatisfiable": sum(not i.satisfiable for i in items)}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
