"""Fare tool over the recorded offer store, for the chat assistant.

For each date of a plan's window it uses the most recent capture: the one-way, adults-only searches of
that route and date whose offers were captured in the latest hour that has any usable offer. Prices are
the supplier's own at that moment, before agency markup, and are never presented as live: `captures`
records when each date was seen, and the assistant states it. A live deployment swaps this tool for
the portal's search API (same `search(plan)` interface).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta

from prv.schema import FlightOption, SearchPlan
from prv.tools.offer_search import offer_options

_SEARCHES_SQL = """
    SELECT s.search_id, max(o.observed_at) AS observed
    FROM searches s JOIN offers o USING (search_id)
    WHERE s.trip_type = 'ONEWAY' AND s.children = 0 AND s.infants = 0
      AND s.origin = ? AND s.destination = ? AND s.departure_date = ?
      AND o.bound = 0 AND o.currency = 'INR' AND o.price_adt IS NOT NULL
      AND o.origin = s.origin AND o.destination = s.destination AND o.departure_date = s.departure_date
    GROUP BY s.search_id
"""


class RecordedFareTool:
    name = "recorded offers"

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.captures: dict[date, str] = {}

    def _latest(self, origin: str, dest: str, day: date) -> tuple[list[str], str | None]:
        rows = self.conn.execute(_SEARCHES_SQL, (origin, dest, day.isoformat())).fetchall()
        if not rows:
            return [], None
        latest = max(row[1] for row in rows)
        hour = latest[:13]
        return sorted(row[0] for row in rows if row[1][:13] == hour), latest

    def day_options(self, origin: str, dest: str, day: date) -> tuple[list[FlightOption], str | None]:
        """The usable offers of one date's latest capture, and when that capture was made."""
        ids, observed = self._latest(origin, dest, day)
        return (offer_options(self.conn, ids, origin, dest, day), observed) if ids else ([], None)

    def segments(self, offer_rowid: int) -> list[dict]:
        """The outbound legs of a stored offer: flight number, carrier, sector and departure."""
        row = self.conn.execute("SELECT segments FROM offers WHERE offer_rowid = ?", (offer_rowid,)).fetchone()
        legs = json.loads(row[0]) if row and row[0] else []
        keep = ("flight_number", "airline", "origin", "destination", "departure")
        return [{k: leg.get(k) for k in keep} for leg in legs if not leg.get("bound")]

    def search(self, plan: SearchPlan) -> list[FlightOption]:
        self.captures = {}
        options: list[FlightOption] = []
        for k in range(-plan.date_flex_days, plan.date_flex_days + 1):
            day = plan.date + timedelta(days=k)
            found, observed = self.day_options(plan.origin, plan.dest, day)
            if observed:
                self.captures[day] = observed
                options += found
        return sorted(options, key=lambda o: (o.fare_per_pax, o.flight_date, o.segment_id))
