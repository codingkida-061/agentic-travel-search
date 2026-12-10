"""Fare sources for the B2B Portal assistant, per travel date, in this order:

1. the portal's own search cache (what agents' searches already fetched), at the agency's price;
2. the recorded supplier responses of the logs, priced by the portal for the agent's agency.

It never runs a live search, never returns a recorded fare the portal has not priced (if the portal is
down the search fails rather than show a net fare), and never serves Fixed Departures (`oms`) from old
data. `sources` and `captures` say, for every date searched in this request (the tool is built per
request), where the offers came from and when they were captured.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Literal

from prv.logs.baggage import parse_baggage_kg
from prv.portal.client import Agent, PortalClient, PortalUnavailable, PriceItem
from prv.schema import FlightOption, SearchPlan

PORTAL_ID_BASE = 1_000_000_000  # portal-cache offers get ids above any recorded offer_rowid
NEVER_FROM_RECORDS = {"oms"}  # own inventory: an old seat count or fare is never safe to show
# the portal's FareStatus values (apply_refundability); a partial refund stays "not stated", as in the offer store
_REFUNDABLE = {"refundable": True, "non_refundable": False}
REQUEST_BUDGET_S = 20.0  # every portal call of one question, together: below the reverse proxy's 30 s

Source = Literal["portal_cache", "recorded"]


def _flight_number(offer: dict, airline: str) -> str:
    """Every leg's carrier-prefixed number joined with "/", as the offer store writes it. Amadeus sends a bare
    top-level number ("511") and only the first leg's; the segments say which carrier and how many legs."""
    def prefixed(number: object, carrier: object) -> str:
        text = str(number or "").replace(" ", "").upper()
        return f"{str(carrier or airline).upper()}{text}" if text.isdigit() else text

    legs = [prefixed(s.get("flight_number"), s.get("airline_code") or s.get("airline"))
            for s in offer.get("segments") or [] if isinstance(s, dict) and s.get("flight_number")]
    return "/".join(legs) if legs else prefixed(offer["flight_number"], airline)


def _cabin(offer: dict) -> str | None:
    legs = [s for s in offer.get("segments") or [] if isinstance(s, dict)]
    value = next((s.get("cabin_class") or s.get("cabin") for s in legs if s.get("cabin_class") or s.get("cabin")),
                 offer.get("cabin_class") or offer.get("cabin"))
    return (str(value).strip().upper() or None) if value else None


def portal_offer_to_option(offer: dict, seats: int, segment_id: int, observed_at: str,
                           source: Literal["portal_cache", "live"] = "portal_cache") -> FlightOption | None:
    """A portal `FlightOffer` (already marked up) as a PRV option. `price` is for the whole party; the
    per-passenger `price_breakdown` is net of markup, so it is not used for the selling price."""
    if (offer.get("currency") or "INR") != "INR" or offer.get("price") is None:
        return None
    try:
        departure = datetime.fromisoformat(str(offer["departure"]))
        airline = str(offer["airline"])
        number = _flight_number(offer, airline)
        origin, dest = str(offer["origin"]), str(offer["destination"])
    except (KeyError, ValueError):
        return None
    seats = max(1, seats)
    base = offer.get("base_price")
    return FlightOption(
        segment_id=segment_id, airline=airline, flight_number=number,
        supplier=str(offer.get("provider") or "portal").lower(), origin=origin, dest=dest,
        flight_date=departure.date(), seats_left=None, fare_per_pax=round_up_rupees(float(offer["price"]) / seats),
        baggage_kg=parse_baggage_kg(offer.get("checked_baggage")),
        refundable=_REFUNDABLE.get(str(offer.get("refundable") or "")), fare_family=offer.get("fare_family"),
        dep_time=departure.strftime("%H:%M"), priced_for_seats=seats, source=source, cabin=_cabin(offer),
        observed_at=observed_at, base_fare_per_pax=round_up_rupees(float(base) / seats) if base is not None else None)


class LayeredFareTool:
    name = "portal cache, then recorded offers"

    def __init__(self, client: PortalClient, agent: Agent, recorded, now: Callable[[], datetime],
                 budget_s: float = REQUEST_BUDGET_S, timer: Callable[[], float] = time.monotonic) -> None:
        self.client, self.agent, self.recorded, self.now = client, agent, recorded, now
        self.sources: dict[date, Source | None] = {}
        self.captures: dict[date, str] = {}
        self._next_id = PORTAL_ID_BASE
        self._timer, self._deadline = timer, timer() + budget_s

    def check_deadline(self) -> None:
        """Before each portal call: one question never waits on the portal longer than the budget."""
        if self._timer() > self._deadline:
            raise PortalUnavailable("the question's portal calls took too long")

    def search(self, plan: SearchPlan) -> list[FlightOption]:
        # sources and captures accumulate over the request: a calendar question searches one day at a time
        options: list[FlightOption] = []
        for k in range(-plan.date_flex_days, plan.date_flex_days + 1):
            day = plan.date + timedelta(days=k)
            source: Source = "portal_cache"
            found, observed = self._cached(plan, day)
            if not found:
                source = "recorded"
                found, observed = self._recorded(plan, day)
            self.sources[day] = source if found else None
            if found:
                self.captures[day] = observed
                options += found
        return sorted(options, key=lambda o: (o.fare_per_pax, o.flight_date, o.segment_id))

    def _cached(self, plan: SearchPlan, day: date) -> tuple[list[FlightOption], str | None]:
        pax = plan.pax
        self.check_deadline()
        result = self.client.cached_search(self.agent.token, plan.origin, plan.dest, day, adults=pax.adt,
                                           children=pax.chd, infants=pax.inf)
        observed = (self.now() - timedelta(seconds=result.max_age_seconds or 0)).isoformat()
        found = []
        for offer in result.offers:
            self._next_id += 1
            option = portal_offer_to_option(offer, pax.seats, self._next_id, observed)
            if option and (option.origin, option.dest, option.flight_date) == (plan.origin, plan.dest, day):
                found.append(option)
        return found, observed

    def _recorded(self, plan: SearchPlan, day: date) -> tuple[list[FlightOption], str | None]:
        options, observed = self.recorded.day_options(plan.origin, plan.dest, day)
        options = [o for o in options if o.supplier not in NEVER_FROM_RECORDS]
        if not options:
            return [], None
        legs = getattr(self.recorded, "segments", None)
        self.check_deadline()
        priced = self.client.price(self.agent.token, [_price_item(o, legs(o.segment_id) if legs else None)
                                                      for o in options])
        return [o.model_copy(update={"fare_per_pax": round_up_rupees(p.price), "base_fare_per_pax": round_up_rupees(p.base_price),
                                     "source": "recorded", "observed_at": observed})
                for o, p in zip(options, priced, strict=True) if p.allowed and p.price is not None], observed


def round_up_rupees(amount: float) -> int:
    """Whole rupees, rounded up like the offer store's own fares: never quote below the real price."""
    return math.ceil(round(amount, 2))


def _price_item(option: FlightOption, segments: list[dict] | None = None) -> PriceItem:
    """Headline fields plus every leg, so a supply rule on one leg of a connection still applies."""
    departure = f"{option.flight_date.isoformat()}T{option.dep_time}:00" if option.dep_time else None
    return PriceItem(supplier=option.supplier, amount=float(option.fare_per_pax), airline=option.airline,
                     flight_number=option.flight_number, origin=option.origin, destination=option.dest,
                     departure=departure, segments=segments or None)
