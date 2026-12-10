"""Fare search worker: retrieves candidate flights for a route and date window.

Retrieval only. It does NOT filter by seats, price, baggage or airline; that is the verifier's
job. Keeping the two apart is what lets the experiments measure the verifier's effect.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

from prv.schema import FlightOption, SearchPlan

_COLUMNS = """segment_id, airline, flight_number, supplier, origin, dest, flight_date, seats_left,
              fare_per_pax, baggage_kg, refundable, fare_family, dep_time"""
_ROUTE_WINDOW_SQL = f"""
    SELECT {_COLUMNS} FROM flights
    WHERE origin = ? AND dest = ? AND flight_date BETWEEN ? AND ?
    ORDER BY fare_per_pax, flight_date, segment_id
"""


def _to_option(row: sqlite3.Row | tuple) -> FlightOption:
    return FlightOption(
        segment_id=row[0], airline=row[1], flight_number=row[2], supplier=row[3], origin=row[4],
        dest=row[5], flight_date=date.fromisoformat(row[6]), seats_left=row[7], fare_per_pax=row[8],
        baggage_kg=row[9], refundable=bool(row[10]), fare_family=row[11], dep_time=row[12],
    )


def search_fares(conn: sqlite3.Connection, origin: str, dest: str, day: date,
                 flex_days: int = 0) -> list[FlightOption]:
    start, end = day - timedelta(days=flex_days), day + timedelta(days=flex_days)
    rows = conn.execute(_ROUTE_WINDOW_SQL, (origin, dest, start.isoformat(), end.isoformat())).fetchall()
    return [_to_option(row) for row in rows]


def search_for_plan(conn: sqlite3.Connection, plan: SearchPlan) -> list[FlightOption]:
    return search_fares(conn, plan.origin, plan.dest, plan.date, plan.date_flex_days)


def all_flights(conn: sqlite3.Connection) -> list[FlightOption]:
    rows = conn.execute(f"SELECT {_COLUMNS} FROM flights ORDER BY segment_id").fetchall()
    return [_to_option(row) for row in rows]
