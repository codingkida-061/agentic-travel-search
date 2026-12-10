"""Fare calendars for RQ4: the cheapest valid fare on each day of a window, from three sources.

- real: the same-snapshot windows of `prv.bench.calendar` (30 windows, 3 snapshots). Nearly flat
  (design 13.9), so they are a realism check, not the main evidence.
- world: non-overlapping weeks of the simulated world (`data/world.db`, Phase 1 Task 10), cheapest
  valid flight per day for one adult.
- synthetic: a transparent price model whose spread is set by `volatility`, for the main RQ4 evidence.
  Every parameter below is an ASSUMPTION, not estimated from our data: a weekday profile (Tue/Wed
  cheapest, Fri/Sun dearest) whose strength varies by route, day-level noise, and occasional sale and
  peak days. volatility 0 is perfectly flat; about 0.25 is as flat as the real windows; results are
  reported across levels so the conclusion does not hang on one setting.
"""

from __future__ import annotations

import math
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

from prv.bench.calendar import CalendarWindow
from prv.schema import Pax, PlanType, SearchPlan
from prv.tools.fare_search import search_fares
from prv.verify.constraints import best_option

WEEKDAY_PROFILE = (1.00, 0.95, 0.94, 1.00, 1.08, 1.03, 1.07)  # Monday .. Sunday (assumed)
NOISE_SIGMA = 0.04      # day-level lognormal noise at volatility 1
SALE_RATE, SALE_FACTOR = 0.08, 0.80
PEAK_RATE, PEAK_FACTOR = 0.04, 1.30
SYNTHETIC_START = date(2027, 1, 4)  # a Monday


@dataclass(frozen=True)
class Calendar:
    calendar_id: str
    route: str
    start: date
    prices: tuple[int | None, ...]  # per day from `start`; None = nothing valid that day
    source: str                     # real | world | synthetic
    group: str                      # report unit: a real snapshot, a world or synthetic route

    @property
    def dates(self) -> list[date]:
        return [self.start + timedelta(days=k) for k in range(len(self.prices))]

    @property
    def end(self) -> date:
        return self.start + timedelta(days=len(self.prices) - 1)

    @property
    def true_min(self) -> int | None:
        valid = [p for p in self.prices if p is not None]
        return min(valid) if valid else None

    @property
    def true_min_index(self) -> int | None:
        low = self.true_min
        return None if low is None else self.prices.index(low)


def from_windows(windows: list[CalendarWindow]) -> list[Calendar]:
    return [Calendar(calendar_id=w.window_id, route=w.route, start=w.start, prices=tuple(w.prices.values()),
                     source="real", group=f"{w.route} {w.snapshot}") for w in windows]


def from_world(conn: sqlite3.Connection, days: int = 7, adults: int = 1) -> list[Calendar]:
    routes = conn.execute("SELECT DISTINCT origin, dest FROM flights ORDER BY origin, dest").fetchall()
    calendars = []
    for origin, dest in routes:
        flown = [date.fromisoformat(row[0]) for row in conn.execute(
            "SELECT DISTINCT flight_date FROM flights WHERE origin = ? AND dest = ? ORDER BY flight_date",
            (origin, dest))]
        if not flown:
            continue
        span = (flown[-1] - flown[0]).days + 1
        for offset in range(0, span - days + 1, days):
            start = flown[0] + timedelta(days=offset)
            prices = []
            for k in range(days):
                day = start + timedelta(days=k)
                plan = SearchPlan(type=PlanType.FARE, origin=origin, dest=dest, date=day, pax=Pax(adt=adults))
                best = best_option(plan, search_fares(conn, origin, dest, day))
                prices.append(best.fare_per_pax if best else None)
            calendars.append(Calendar(calendar_id=f"world-{origin}{dest}-{start}", route=f"{origin}-{dest}",
                                      start=start, prices=tuple(prices), source="world",
                                      group=f"{origin}-{dest}"))
    return calendars


def synthetic_calendars(routes: int, weeks: int, volatility: float, seed: int,
                        days: int = 7) -> list[Calendar]:
    """`weeks` consecutive windows for each of `routes` synthetic routes; earlier weeks are a later
    week's history."""
    rng = random.Random(seed)
    calendars = []
    for r in range(routes):
        base = rng.uniform(4000, 30000)
        strength = volatility * rng.uniform(0.5, 1.5)
        profile = [w ** strength for w in WEEKDAY_PROFILE]
        first = SYNTHETIC_START + timedelta(days=rng.randrange(7))  # windows start on any weekday
        route = f"SYN-{r:03d}"
        for k in range(weeks):
            start = first + timedelta(days=7 * k)
            prices = []
            for d in range(days):
                day = start + timedelta(days=d)
                price = base * profile[day.weekday()] * math.exp(rng.gauss(0, NOISE_SIGMA * volatility))
                if rng.random() < SALE_RATE * volatility:
                    price *= SALE_FACTOR
                if rng.random() < PEAK_RATE * volatility:
                    price *= PEAK_FACTOR
                prices.append(round(price / 10) * 10)
            calendars.append(Calendar(calendar_id=f"syn-v{volatility:g}-s{seed}-{r:03d}-w{k}", route=route,
                                      start=start, prices=tuple(prices), source="synthetic", group=route))
    return calendars
