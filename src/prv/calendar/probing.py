"""Probing strategies for budget-aware fare-calendar search (RQ4).

Each probe is one single-day fare search (in production, one supplier fan-out). A strategy picks the
next day to probe from what it has seen so far; after `budget` probes the cheapest valid day seen is
the answer, and its regret is the rupees above the window's true cheapest day.

    exhaustive      every day in date order (the cost upper bound)
    random          a random unprobed day
    coarse_to_fine  the middle and both ends, then the neighbours of the cheapest day seen, walking
                    towards the side whose nearest known price is lower
    prior_guided    days in order of a weekday price prior learned from earlier windows of the route;
                    with no history it behaves exactly like coarse_to_fine
    llm             asks a language model for the next day; falls back to coarse_to_fine on a reply
                    it cannot use (the model itself is plugged in later)
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date

from prv.calendar.calendars import Calendar

PriceOf = Callable[[int], int | None]


@dataclass
class ProbeContext:
    dates: list[date]
    history: Sequence[Calendar] = ()
    rng: random.Random = field(default_factory=lambda: random.Random(0))


@dataclass(frozen=True)
class ProbeRun:
    probed: list[int]
    observed: dict[int, int | None]
    best_index: int | None
    best_price: int | None
    regret: int | None  # None when nothing valid was probed (or the window has no valid day)
    found: bool


def _cheapest_seen(observed: dict[int, int | None]) -> int | None:
    valid = [(price, index) for index, price in observed.items() if price is not None]
    return min(valid)[1] if valid else None


def _unprobed(n: int, observed: dict[int, int | None]) -> list[int]:
    return [k for k in range(n) if k not in observed]


class Exhaustive:
    name = "exhaustive"

    def choose(self, observed: dict[int, int | None], context: ProbeContext) -> int:
        return _unprobed(len(context.dates), observed)[0]


class RandomOrder:
    name = "random"

    def choose(self, observed: dict[int, int | None], context: ProbeContext) -> int:
        return context.rng.choice(_unprobed(len(context.dates), observed))


class CoarseToFine:
    name = "coarse_to_fine"

    def choose(self, observed: dict[int, int | None], context: ProbeContext) -> int:
        n = len(context.dates)
        unprobed = _unprobed(n, observed)
        for coarse in (n // 2, 0, n - 1):
            if coarse in unprobed:
                return coarse
        best = _cheapest_seen(observed)
        if best is not None:
            sides = []
            for step in (-1, 1):
                neighbour = best + step
                if neighbour in unprobed:
                    known = [observed[k] for k in range(neighbour, -1 if step < 0 else n, step)
                             if observed.get(k) is not None]
                    sides.append((known[0] if known else float("inf"), step, neighbour))
            if sides:
                return min(sides)[2]
        # nothing next to the cheapest day: the unprobed day farthest from every probed one
        return max(unprobed, key=lambda k: (min(abs(k - j) for j in observed), -k))


@dataclass
class WeekdayPrior:
    """Mean price of each weekday relative to its window's mean, over earlier windows."""

    factors: dict[int, float]

    @classmethod
    def fit(cls, history: Sequence[Calendar]) -> WeekdayPrior:
        ratios: dict[int, list[float]] = defaultdict(list)
        for cal in history:
            valid = [p for p in cal.prices if p is not None]
            if not valid:
                continue
            mean = sum(valid) / len(valid)
            for day, price in zip(cal.dates, cal.prices, strict=True):
                if price is not None:
                    ratios[day.weekday()].append(price / mean)
        return cls({wd: sum(r) / len(r) for wd, r in ratios.items()})

    def factor(self, weekday: int) -> float:
        return self.factors.get(weekday, 1.0)


class PriorGuided:
    name = "prior_guided"

    def __init__(self) -> None:
        self._fallback = CoarseToFine()

    def choose(self, observed: dict[int, int | None], context: ProbeContext) -> int:
        if not context.history:
            return self._fallback.choose(observed, context)
        prior = WeekdayPrior.fit(context.history)
        middle = len(context.dates) // 2
        return min(_unprobed(len(context.dates), observed),
                   key=lambda k: (prior.factor(context.dates[k].weekday()), abs(k - middle), k))


class LLMProber:
    name = "llm"

    def __init__(self, ask: Callable[[str], str] | None) -> None:
        self.ask = ask
        self._fallback = CoarseToFine()

    @staticmethod
    def prompt(observed: dict[int, int | None], context: ProbeContext) -> str:
        lines = ["Find the cheapest day to fly. Each probe costs one search. Days:"]
        for k, day in enumerate(context.dates):
            if k not in observed:
                state = "unprobed"
            elif observed[k] is None:
                state = "probed, no valid fare"
            else:
                state = f"probed, cheapest valid fare Rs {observed[k]}"
            lines.append(f"{k}: {day.isoformat()} ({day:%a}) {state}")
        lines.append("Reply with the number of ONE unprobed day to search next.")
        return "\n".join(lines)

    def choose(self, observed: dict[int, int | None], context: ProbeContext) -> int:
        if self.ask is None:
            raise RuntimeError("LLMProber needs a model: pass ask=<callable from prompt to reply>")
        reply = self.ask(self.prompt(observed, context))
        match = re.search(r"\d+", reply or "")
        if match and int(match[0]) in _unprobed(len(context.dates), observed):
            return int(match[0])
        return self._fallback.choose(observed, context)


def probe(dates: list[date], price_of: PriceOf, strategy, budget: int, history: Sequence[Calendar] = (),
          rng: random.Random | None = None) -> tuple[list[int], dict[int, int | None]]:
    """Probe up to `budget` days; `price_of(k)` performs the search for day k."""
    context = ProbeContext(dates=dates, history=history, rng=rng or random.Random(0))
    observed: dict[int, int | None] = {}
    probed: list[int] = []
    for _ in range(min(budget, len(dates))):
        k = strategy.choose(observed, context)
        if k in observed or not 0 <= k < len(dates):
            raise ValueError(f"{strategy.name} chose day {k}, which is probed already or out of range")
        observed[k] = price_of(k)
        probed.append(k)
    return probed, observed


def run_probes(calendar: Calendar, strategy, budget: int, history: Sequence[Calendar] = (),
               rng: random.Random | None = None) -> ProbeRun:
    probed, observed = probe(calendar.dates, lambda k: calendar.prices[k], strategy, budget, history, rng)
    best = _cheapest_seen(observed)
    best_price = None if best is None else observed[best]
    true_min = calendar.true_min
    regret = None if best_price is None or true_min is None else best_price - true_min
    return ProbeRun(probed=probed, observed=observed, best_index=best, best_price=best_price, regret=regret,
                    found=best is not None)
