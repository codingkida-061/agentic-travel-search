"""Real fare-calendar track (RQ4): seven-day windows of consecutive departure dates from one snapshot.

A snapshot is every one-way, adults-only search on one route, for one party size, whose offers were
captured in the same UTC hour, so all prices in a window were on sale at the same time. Searches the
cleaning step dropped are used too: cleaning removes repeated and scripted traffic from the query
distribution, but their replayed supplier prices are just as real. `clean_only` says whether every
search of a window survived cleaning, so results can be reported both ways.

Per date, a window keeps the cheapest valid offer for the party (same oracle as the fare track), which
is what a probing strategy pays to learn. Overlapping windows of one snapshot share prices, so report
results per snapshot as well as per window.

Each window also becomes one benchmark item: a fare plan centred on the window with date_flex_days 3
("cheapest date in this week"), rendered with the fare templates, whose gold is the cheapest valid
offer over the window.

    uv run python -m prv.bench.calendar --offers data/interim/offers.db \\
        --windows data/bench/calendar_windows.jsonl --out data/bench/real_calendar.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

from prv.bench.fare import TEMPLATES
from prv.bench.items import BenchItem, write_jsonl
from prv.bench.real_fare import place_name
from prv.normalize.airports import default_resolver
from prv.schema import Pax, PlanType, SearchPlan
from prv.tools.offer_search import offer_airports, offer_options, open_offers, search_offers_for_plan
from prv.verify.constraints import best_option, valid_options

WINDOW_DAYS = 7

_SNAPSHOT_SQL = """
    SELECT s.search_id, s.origin, s.destination, s.departure_date, s.adult, s.clean,
           substr(min(o.observed_at), 1, 13) AS hour
    FROM searches s JOIN offers o USING (search_id)
    WHERE s.trip_type = 'ONEWAY' AND s.children = 0 AND s.infants = 0 AND s.departure_date IS NOT NULL
      AND o.bound = 0 AND o.currency = 'INR' AND o.price_adt IS NOT NULL
      AND o.origin = s.origin AND o.destination = s.destination AND o.departure_date = s.departure_date
    GROUP BY s.search_id
    ORDER BY s.search_id
"""


@dataclass(frozen=True)
class CalendarWindow:
    window_id: str
    route: str
    origin: str
    dest: str
    snapshot: str                 # capture hour, "YYYY-MM-DDTHH" (UTC)
    adults: int
    start: date
    end: date
    search_ids: list[str]         # the searches whose departure date is in the window
    prices: dict[str, int]        # ISO date -> cheapest valid adult fare that day
    offer_ids: dict[str, int]     # ISO date -> offer_rowid of that cheapest offer
    cheapest_date: date
    cheapest_price: int
    clean_only: bool
    tags: list[str] = field(default_factory=list)


def _snapshots(conn: sqlite3.Connection) -> dict[tuple[str, str, str, int], dict[date, list[sqlite3.Row]]]:
    snapshots: dict[tuple[str, str, str, int], dict[date, list[sqlite3.Row]]] = defaultdict(
        lambda: defaultdict(list))
    for row in conn.execute(_SNAPSHOT_SQL):
        key = (row["origin"], row["destination"], row["hour"], row["adult"])
        snapshots[key][date.fromisoformat(row["departure_date"])].append(row)
    return snapshots


def _day_plan(origin: str, dest: str, day: date, adults: int, flex: int = 0) -> SearchPlan:
    return SearchPlan(type=PlanType.FARE, origin=origin, dest=dest, date=day, date_flex_days=flex,
                      pax=Pax(adt=adults))


def find_windows(conn: sqlite3.Connection, days: int = WINDOW_DAYS) -> list[CalendarWindow]:
    windows: list[CalendarWindow] = []
    for (origin, dest, hour, adults), by_day in sorted(_snapshots(conn).items()):
        cheapest: dict[date, tuple[int, int]] = {}
        for day, rows in by_day.items():
            ids = [row["search_id"] for row in rows]
            best = best_option(_day_plan(origin, dest, day, adults), offer_options(conn, ids, origin, dest, day))
            if best is not None:
                cheapest[day] = (best.fare_per_pax, best.segment_id)
        for start in sorted(cheapest):
            span = [start + timedelta(days=k) for k in range(days)]
            if not all(day in cheapest for day in span):
                continue
            rows = [row for day in span for row in by_day[day]]
            low = min(cheapest[day][0] for day in span)
            windows.append(CalendarWindow(
                window_id=f"cal-{origin}{dest}-{hour}-{adults}a-{start.isoformat()}",
                route=f"{origin}-{dest}", origin=origin, dest=dest, snapshot=hour, adults=adults,
                start=start, end=span[-1], search_ids=sorted(row["search_id"] for row in rows),
                prices={day.isoformat(): cheapest[day][0] for day in span},
                offer_ids={day.isoformat(): cheapest[day][1] for day in span},
                cheapest_date=next(day for day in span if cheapest[day][0] == low), cheapest_price=low,
                clean_only=all(row["clean"] for row in rows),
            ))
    return windows


def calendar_items(conn: sqlite3.Connection, windows: list[CalendarWindow], seed: int = 23,
                   styles: tuple[str, ...] = ("gds", "loose", "plain")) -> list[BenchItem]:
    rng = random.Random(seed)
    served = offer_airports(conn)
    resolver = default_resolver()
    flex = WINDOW_DAYS // 2
    items: list[BenchItem] = []
    for window in windows:
        plan = _day_plan(window.origin, window.dest, window.start + timedelta(days=flex), window.adults, flex)
        candidates = search_offers_for_plan(conn, plan, window.search_ids)
        valid = valid_options(plan, candidates)
        best = best_option(plan, candidates)
        style = rng.choice(styles)
        template, render = rng.choice(TEMPLATES[style])
        query = render(plan, place_name(resolver, plan.origin, served), place_name(resolver, plan.dest, served))
        items.append(BenchItem(
            item_id=f"real-calendar-{seed}-{len(items):05d}", problem_type="calendar", style=style,
            template=template, query=query, plan=plan.model_dump(mode="json"), satisfiable=best is not None,
            gold_valid_ids=[o.segment_id for o in valid], gold_best_id=best.segment_id if best else None,
            gold_best_price=best.fare_per_pax if best else None,
            context={"track": "real", "search_ids": window.search_ids, "as_of": window.snapshot[:10],
                     "window_id": window.window_id, "clean_only": window.clean_only},
        ))
    return items


def _window_json(window: CalendarWindow) -> dict:
    data = asdict(window)
    for key in ("start", "end", "cheapest_date"):
        data[key] = data[key].isoformat()
    return data


def write_windows(windows: list[CalendarWindow], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(_window_json(w)) + "\n" for w in windows)


def read_windows(path: Path | str) -> list[CalendarWindow]:
    windows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                data = json.loads(line)
                for key in ("start", "end", "cheapest_date"):
                    data[key] = date.fromisoformat(data[key])
                windows.append(CalendarWindow(**data))
    return windows


def summary(windows: list[CalendarWindow]) -> dict:
    snapshots = sorted({(w.route, w.snapshot, w.adults) for w in windows})
    return {
        "windows": len(windows),
        "windows_clean_only": sum(w.clean_only for w in windows),
        "snapshots": [{"route": r, "snapshot": s, "adults": a,
                       "windows": sum((w.route, w.snapshot, w.adults) == (r, s, a) for w in windows)}
                      for r, s, a in snapshots],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Find real fare-calendar windows and their benchmark items")
    parser.add_argument("--offers", type=Path, default=Path("data/interim/offers.db"))
    parser.add_argument("--windows", type=Path, default=Path("data/bench/calendar_windows.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/bench/real_calendar.jsonl"))
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    conn = open_offers(args.offers)
    windows = find_windows(conn)
    write_windows(windows, args.windows)
    write_jsonl(calendar_items(conn, windows, args.seed), args.out)
    print(json.dumps(summary(windows), indent=2))


if __name__ == "__main__":
    main()
