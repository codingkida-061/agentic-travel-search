"""Backtested fare estimates from the recorded month of supplier responses.

A sample is the cheapest usable INR adult fare of one recorded one-way, adults-only search (Fixed
Departures excluded: own inventory is never estimated). An estimate for a route and travel date uses the
samples of that route whose lead time (departure minus search date) is within LEAD_WINDOW_DAYS of the
asked lead time, and only when there are at least MIN_SAMPLES of them: the range is the 25th-75th
percentile, the typical price the median, all net of markup (the portal prices it for the agency).

The error is measured, not assumed: the samples searched in the last HOLDOUT_DAYS days of the logs are
held out, each is predicted with the median of the earlier samples under the same rule, and the mean
absolute percentage error is reported when at least MIN_BACKTEST held-out samples could be predicted.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

from prv.answer.compose import PriceEstimate

MIN_SAMPLES = 20
LEAD_WINDOW_DAYS = 7
HOLDOUT_DAYS = 7
MIN_BACKTEST = 5

# One row per search: SQLite returns the bare columns (supplier) from the row holding min(price_adt).
_SAMPLES_SQL = """
    SELECT s.origin, s.destination, s.departure_date, substr(s.ts, 1, 10), min(o.price_adt), o.supplier
    FROM searches s JOIN offers o USING (search_id)
    WHERE s.trip_type = 'ONEWAY' AND s.children = 0 AND s.infants = 0
      AND o.bound = 0 AND o.currency = 'INR' AND o.price_adt IS NOT NULL AND o.supplier != 'oms'
      AND o.origin = s.origin AND o.destination = s.destination AND o.departure_date = s.departure_date
    GROUP BY s.search_id
    ORDER BY s.origin, s.destination, s.departure_date, s.ts
"""


@dataclass(frozen=True)
class Sample:
    origin: str
    dest: str
    departure: date
    searched: date
    price: int
    supplier: str

    @property
    def lead(self) -> int:
        return (self.departure - self.searched).days


def _query(db_path: Path) -> list[Sample]:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(_SAMPLES_SQL).fetchall()
    finally:
        conn.close()
    return [Sample(o, d, date.fromisoformat(dep), date.fromisoformat(searched), math.ceil(price), supplier)
            for o, d, dep, searched, price, supplier in rows if dep and searched]


def load_samples(db_path: Path, cache_path: Path | None = None) -> list[Sample]:
    """The samples of the offer store, cached as JSON next to it until the store's size or mtime change."""
    stat = Path(db_path).stat()
    stamp = [stat.st_size, stat.st_mtime_ns]
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("stamp") == stamp:
            return [Sample(s["origin"], s["dest"], date.fromisoformat(s["departure"]),
                           date.fromisoformat(s["searched"]), s["price"], s["supplier"]) for s in cached["samples"]]
    samples = _query(db_path)
    if cache_path is not None:
        rows = [{**asdict(s), "departure": s.departure.isoformat(), "searched": s.searched.isoformat()}
                for s in samples]
        try:
            cache_path.write_text(json.dumps({"stamp": stamp, "samples": rows}), encoding="utf-8")
        except OSError:
            pass  # a read-only data mount: keep the samples in memory, query again on the next start
    return samples


def _near(samples: list[Sample], lead: int) -> list[Sample]:
    return [s for s in samples if abs(s.lead - lead) <= LEAD_WINDOW_DAYS]


class FareEstimator:
    def __init__(self, samples: list[Sample]) -> None:
        self._routes: dict[tuple[str, str], list[Sample]] = defaultdict(list)
        for sample in samples:
            self._routes[(sample.origin, sample.dest)].append(sample)
        self._last = max((s.searched for s in samples), default=None)
        self._errors: dict[tuple[str, str], float | None] = {}

    def estimate(self, origin: str, dest: str, day: date, today: date) -> PriceEstimate | None:
        lead = (day - today).days
        if lead < 0:
            return None
        pool = _near(self._routes.get((origin, dest), []), lead)
        if len(pool) < MIN_SAMPLES:
            return None
        low, typical, high = statistics.quantiles([s.price for s in pool], n=4, method="inclusive")
        suppliers = Counter(s.supplier for s in pool)
        top = max(suppliers.values())
        return PriceEstimate(low=round(low), typical=round(typical), high=round(high), samples=len(pool),
                             error_pct=self.error_pct(origin, dest),
                             supplier=min(name for name, n in suppliers.items() if n == top))

    def error_pct(self, origin: str, dest: str) -> float | None:
        route = (origin, dest)
        if route not in self._errors:
            self._errors[route] = self._backtest(self._routes.get(route, []))
        return self._errors[route]

    def _backtest(self, samples: list[Sample]) -> float | None:
        if self._last is None:
            return None
        cutoff = self._last - timedelta(days=HOLDOUT_DAYS)
        train = [s for s in samples if s.searched <= cutoff]
        errors = []
        for held in (s for s in samples if s.searched > cutoff):
            pool = _near(train, held.lead)
            if len(pool) >= MIN_SAMPLES:
                errors.append(abs(statistics.median(s.price for s in pool) - held.price) / held.price)
        return round(100 * statistics.fmean(errors), 1) if len(errors) >= MIN_BACKTEST else None
