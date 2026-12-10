"""Fare search over the real offer store (replayed supplier responses, `prv.logs.offer_store`).

Candidates come only from the offers of the searches named (one snapshot), so a benchmark item's
gold answer and a system's answer are computed from the same prices. Like the world tool it retrieves
by route and date window only; the verifier decides what satisfies a plan.

How a stored offer becomes a FlightOption:
- Only outbound (bound 0) offers in INR with an adult price are used; non-INR offers are flagged in
  the store, never converted.
- `fare_per_pax` is the adult fare rounded UP to whole rupees, so a budget check can never pass on
  rounding.
- `baggage_kg` is the checked weight; pieces with no stated weight and unknown allowances stay None.
- `seats_left` is the supplier's seat count or None; `priced_for_seats` is the party the search asked
  for (adults + children), which the supplier priced the offer for.
- `refundable` is True / False for a stated yes / no; partial and unknown are None.
- `segment_id` is the store's `offer_rowid`; `flight_number` joins a connection's flights with "/".
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

from prv.schema import FlightOption, SearchPlan

_REFUNDABLE = {"yes": True, "no": False}
_SQL = """
    SELECT o.offer_rowid, o.airline, o.flight_numbers, o.supplier, o.origin, o.destination,
           o.departure_date, o.seats_available, o.price_adt, o.baggage_kg, o.refundable, o.fare_family,
           o.departure, s.adult + s.children, o.cabin
    FROM offers o JOIN searches s USING (search_id)
    WHERE o.search_id IN ({ids}) AND o.bound = 0 AND o.currency = 'INR' AND o.price_adt IS NOT NULL
      AND o.origin = ? AND o.destination = ? AND o.departure_date BETWEEN ? AND ?
    ORDER BY o.price_adt, o.departure_date, o.offer_rowid
"""


def open_offers(path: Path | str, check_same_thread: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    return conn


def _dep_time(departure: str | None) -> str | None:
    """'HH:MM' from an ISO local datetime such as '2026-10-06T22:10:00+05:30'."""
    if not departure or len(departure) < 16 or departure[10] != "T":
        return None
    return departure[11:16]


def _to_option(row: sqlite3.Row | tuple) -> FlightOption:
    numbers = json.loads(row[2]) if row[2] else []
    return FlightOption(
        segment_id=row[0], airline=row[1], flight_number="/".join(numbers), supplier=row[3], origin=row[4],
        dest=row[5], flight_date=date.fromisoformat(row[6]), seats_left=row[7],
        fare_per_pax=math.ceil(row[8]), baggage_kg=row[9], refundable=_REFUNDABLE.get(row[10]),
        fare_family=row[11], dep_time=_dep_time(row[12]), priced_for_seats=row[13],
        cabin=str(row[14]).upper() if len(row) > 14 and row[14] else None,
    )


def offer_options(conn: sqlite3.Connection, search_ids: Sequence[str], origin: str, dest: str, day: date,
                  flex_days: int = 0) -> list[FlightOption]:
    if not search_ids:
        return []
    start, end = day - timedelta(days=flex_days), day + timedelta(days=flex_days)
    sql = _SQL.format(ids=", ".join("?" * len(search_ids)))
    rows = conn.execute(sql, (*search_ids, origin, dest, start.isoformat(), end.isoformat())).fetchall()
    return [_to_option(row) for row in rows]


def snapshot_options(conn: sqlite3.Connection, search_ids: Sequence[str]) -> list[FlightOption]:
    """Every usable offer of the searches, whatever its route or date (alternate airports included)."""
    if not search_ids:
        return []
    sql = _SQL.format(ids=", ".join("?" * len(search_ids))).replace(
        "AND o.origin = ? AND o.destination = ? AND o.departure_date BETWEEN ? AND ?", "")
    return [_to_option(row) for row in conn.execute(sql, tuple(search_ids)).fetchall()]


def search_offers_for_plan(conn: sqlite3.Connection, plan: SearchPlan,
                           search_ids: Sequence[str]) -> list[FlightOption]:
    return offer_options(conn, search_ids, plan.origin, plan.dest, plan.date, plan.date_flex_days)


def offer_airports(conn: sqlite3.Connection) -> set[str]:
    """Airports agents searched for: the planner's `served` set on the real tracks."""
    rows = conn.execute("SELECT origin FROM searches UNION SELECT destination FROM searches").fetchall()
    return {row[0] for row in rows if row[0]}


def offer_airlines(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT DISTINCT airline FROM offers").fetchall()
    return {row[0] for row in rows if row[0]}
