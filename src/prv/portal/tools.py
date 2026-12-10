"""The agent's tools over the B2B Portal, for one signed-in travel agent.

    search_fares        cache first; on a miss, live Fixed Departures (OMS), then every other supplier
    compare_suppliers   the cheapest option of each airline, and the same flight in the same cabin from
                        several suppliers with the cheapest marked
    fare_calendar       per day: the cached fare, else a predicted fare from the recorded month (no live
                        searches: a week would be seven supplier fan-outs)
    fare_rules_search   passages of the airlines' fare rules (RAG)

Every tool returns a small JSON-ready dict for the model, or `{"error": "..."}` for input it cannot use: a
model's mistake is something to tell it, not a crash. What the tools guarantee, whatever the model asks:
only offers that satisfy the request are returned (the PRV verifier), prices are the agency's (the portal
applies markup and supply rules), supplier names are replaced by "Option A/B" without `supplier.view`,
and no internal id is included. The same functions are served over MCP by `prv.portal.mcp_server`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from string import ascii_uppercase

from pydantic import ValidationError

from prv.answer.compare import compare
from prv.api.contract import ESTIMATE_LABEL, IST, source_label
from prv.normalize.airports import default_resolver
from prv.normalize.dates import MONTH_NUMBER, MONTHS, next_occurrence, parse_travel_date
from prv.portal.client import Agent, PortalClient, PortalUnavailable, PriceItem
from prv.portal.fares import PORTAL_ID_BASE, portal_offer_to_option, round_up_rupees
from prv.schema import FlightOption, Pax, PlanType, SearchPlan
from prv.verify.constraints import valid_options

MAX_OFFERS = 8
MAX_CALENDAR_DAYS = 14
RULE_TEXT_CHARS = 1200
PORTAL_DOWN = "The portal is not reachable right now."
_CODE = re.compile(r"^[A-Za-z]{3}$")


class _BadInput(Exception):
    pass


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTH_FIRST = re.compile(r"\b(" + "|".join(MONTHS) + r")[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.IGNORECASE)
_OF_NEXT_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+of\s+next\s+month\b")
_ORDINAL = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b")


def resolve_date(text: str, today: date) -> date | None:
    """A travel date as the agent wrote it: 2026-12-03, "3 Dec", "Dec 3rd", "today", "tomorrow", "day after
    tomorrow", "3rd of next month", or a weekday ("Friday", "next Friday": its next occurrence after today).
    None when it names no single day ("next week"). Read here, not by the model: models get date
    arithmetic wrong."""
    words = " ".join(str(text).lower().replace(",", " ").split())
    if words in ("today", "tonight"):
        return today
    if "day after tomorrow" in words:
        return today + timedelta(days=2)
    if "tomorrow" in words:
        return today + timedelta(days=1)
    if match := _OF_NEXT_MONTH.search(words):
        year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        try:
            return date(year, month, int(match[1]))
        except ValueError:
            return None
    if match := _MONTH_FIRST.search(words):
        return next_occurrence(int(match[2]), MONTH_NUMBER[match[1][:3].upper()], today)
    if found := parse_travel_date(_ORDINAL.sub(r"\1", words), today):
        return found
    for index, name in enumerate(_WEEKDAYS):
        if re.search(rf"\b({name}|{name[:3]})\b", words):
            return today + timedelta(days=(index - today.weekday()) % 7 or 7)
    return None


def _fare(option: FlightOption) -> str:
    return "not stated" if option.baggage_kg is None else f"{option.baggage_kg} kg"


def _cities(plan: SearchPlan) -> dict:
    """The cities searched, so a wrong airport is visible in the result (and to the model)."""
    resolver = default_resolver()
    return {"from": (resolver.city_of(plan.origin) or plan.origin).title(),
            "to": (resolver.city_of(plan.dest) or plan.dest).title()}


def _day(day: date) -> str:
    """The date in words, weekday first, so a reply names the day the search was really for."""
    return f"{day:%A} {day.day} {day:%B %Y}"


def _party(plan: SearchPlan) -> dict:
    return {"adults": plan.pax.adt, "children": plan.pax.chd, "infants": plan.pax.inf}


class PortalTools:
    def __init__(self, client: PortalClient, agent: Agent, *, estimator=None, rules: Callable | None = None,
                 clock: Callable[[], datetime] | None = None) -> None:
        self.client, self.agent, self.estimator, self.rules = client, agent, estimator, rules
        self.clock = clock or (lambda: datetime.now(IST))
        self._next_id = PORTAL_ID_BASE

    # --- input ---------------------------------------------------------------------------------------

    def _plan(self, origin, dest, day, adults=1, children=0, infants=0, max_price_per_person=None,
              baggage_kg=None, airline=None) -> SearchPlan:
        # the tool resolves names: a model copies "Mumbai" reliably but recalls codes badly (it sent MBL)
        codes = []
        for place in (origin, dest):
            code = default_resolver().to_code(str(place))
            if code is None:
                raise _BadInput(f"I don't know the airport or city {str(place)!r}; give a city name or a "
                                "3-letter airport code, for example Mumbai or BOM")
            codes.append(code)
        origin, dest = codes
        travel = resolve_date(str(day), self.clock().date())
        if travel is None:
            raise _BadInput(f"I can't read the date {str(day)!r}; give one day, like 'tomorrow', 'next Friday', "
                            "'3 Dec' or 2026-12-03")
        if travel < self.clock().date():
            raise _BadInput(f"{travel.isoformat()} is in the past; today is {self.clock().date().isoformat()}")
        if not (1 <= int(adults) <= 9 and 0 <= int(children) <= 9 and 0 <= int(infants) <= 9):
            raise _BadInput("the portal searches 1-9 adults and up to 9 children and 9 infants")
        try:
            return SearchPlan(type=PlanType.FARE, origin=str(origin).upper(), dest=str(dest).upper(), date=travel,
                              pax=Pax(adt=int(adults), chd=int(children), inf=int(infants)),
                              max_price_per_pax=max_price_per_person, baggage_kg=baggage_kg,
                              airline=str(airline).upper() if airline else None)
        except ValidationError as error:
            raise _BadInput(str(error.errors()[0].get("msg", "invalid request"))) from None

    # --- gathering offers ----------------------------------------------------------------------------

    def _options(self, offers: list[dict], plan: SearchPlan, day: date, source: str, observed: str) -> list:
        found = []
        for offer in offers:
            self._next_id += 1
            option = portal_offer_to_option(offer, plan.pax.seats, self._next_id, observed, source)
            if option and (option.origin, option.dest, option.flight_date) == (plan.origin, plan.dest, day):
                found.append(option)
        return found

    def _cached(self, plan: SearchPlan, day: date) -> list[FlightOption]:
        pax = plan.pax
        result = self.client.cached_search(self.agent.token, plan.origin, plan.dest, day, adults=pax.adt,
                                           children=pax.chd, infants=pax.inf)
        observed = (self.clock() - timedelta(seconds=result.max_age_seconds or 0)).isoformat()
        return self._options(result.offers, plan, day, "portal_cache", observed)

    def _live(self, plan: SearchPlan) -> list[FlightOption]:
        """Fixed Departures first, then every supplier; an offer both searches return is kept once."""
        pax, seen, merged = plan.pax, set(), []
        for provider in ("oms", None):
            for offer in self.client.live_search(self.agent.token, plan.origin, plan.dest, plan.date, adults=pax.adt,
                                                 children=pax.chd, infants=pax.inf, provider=provider):
                key = (str(offer.get("provider")).lower(), offer.get("flight_number"), offer.get("departure"),
                       offer.get("price"), offer.get("fare_family"))
                if key not in seen:
                    seen.add(key)
                    merged.append(offer)
        return self._options(merged, plan, plan.date, "live", self.clock().isoformat())

    def _gather(self, plan: SearchPlan, live: bool) -> tuple[list[FlightOption], list[FlightOption], list[str]]:
        searched = ["cache"]
        options = self._cached(plan, plan.date)
        if not options and live:
            options = self._live(plan)
            searched += ["fixed departures", "suppliers"]
        valid = sorted(valid_options(plan, options), key=lambda o: (o.fare_per_pax, o.segment_id))
        return options, valid, searched

    # --- output --------------------------------------------------------------------------------------

    def _names(self, options: list[FlightOption]) -> Callable[[str], str]:
        if self.agent.can_see_supplier:
            return str
        order = list(dict.fromkeys(o.supplier for o in options))
        labels = {name: f"Option {ascii_uppercase[k] if k < 26 else k + 1}" for k, name in enumerate(order)}
        return lambda name: labels.get(name, "Option")

    def _offer(self, option: FlightOption, seats: int, names: Callable[[str], str]) -> dict:
        refundable = {True: "yes", False: "no", None: "not stated"}[option.refundable]
        return {"flight": option.flight_number, "airline": option.airline, "date": option.flight_date.isoformat(),
                "departs": option.dep_time, "price_per_person": option.fare_per_pax,
                "price_total": option.fare_per_pax * seats, "baggage": _fare(option), "refundable": refundable,
                "cabin": option.cabin, "fare_family": option.fare_family, "supplier": names(option.supplier),
                "source": source_label(option, self.clock())}

    # --- tools ---------------------------------------------------------------------------------------

    def search_fares(self, origin: str, dest: str, date: str, adults: int = 1, children: int = 0, infants: int = 0,
                     max_price_per_person: int | None = None, baggage_kg: int | None = None,
                     airline: str | None = None, live: bool = True) -> dict:
        try:
            plan = self._plan(origin, dest, date, adults, children, infants, max_price_per_person, baggage_kg, airline)
            options, valid, searched = self._gather(plan, live)
        except _BadInput as error:
            return {"error": str(error)}
        except PortalUnavailable:
            return {"error": PORTAL_DOWN}
        names = self._names(valid)
        offers = [self._offer(o, plan.pax.seats, names) for o in valid[:MAX_OFFERS]]
        result = {"route": f"{plan.origin}-{plan.dest}", **_cities(plan), "date": plan.date.isoformat(),
                  "day": _day(plan.date), "party": _party(plan), "searched": searched, "offers": offers, "cheapest": offers[0] if offers else None, "found": len(valid),
                  "left_out": len(options) - len(valid)}
        if not offers:
            result["note"] = ("Nothing in the portal cache for this route and date. A live search was not run."
                              if searched == ["cache"] else
                              "No offer satisfies the request." if options else "The suppliers returned no offers.")
        return result

    def compare_suppliers(self, origin: str, dest: str, date: str, adults: int = 1, children: int = 0,
                          infants: int = 0, live: bool = True) -> dict:
        try:
            plan = self._plan(origin, dest, date, adults, children, infants)
            _, valid, searched = self._gather(plan, live)
        except _BadInput as error:
            return {"error": str(error)}
        except PortalUnavailable:
            return {"error": PORTAL_DOWN}
        names, comparison = self._names(valid), compare(valid)
        same = [{"flight": g.flight_number, "departs": g.dep_time, "cabin": g.cabin,
                 "saving": g.sellers[-1].fare_per_pax - g.sellers[0].fare_per_pax,
                 "sellers": [{"supplier": names(s.supplier), "price_per_person": s.fare_per_pax,
                              "cheapest": s.cheapest} for s in g.sellers]}
                for g in comparison.same_flight]
        return {"route": f"{plan.origin}-{plan.dest}", **_cities(plan), "date": plan.date.isoformat(),
                "day": _day(plan.date), "party": _party(plan), "searched": searched, "by_airline": [self._offer(o, plan.pax.seats, names) for o in comparison.airlines],
                "same_flight": sorted(same, key=lambda g: -g["saving"])}

    def fare_calendar(self, origin: str, dest: str, start_date: str, days: int = 7, adults: int = 1) -> dict:
        try:
            first = self._plan(origin, dest, start_date, adults)
            span = [first.date + timedelta(days=k) for k in range(max(1, min(int(days), MAX_CALENDAR_DAYS)))]
            real: dict[date, FlightOption] = {}
            for day in span:
                plan = first.model_copy(update={"date": day})
                valid = valid_options(plan, self._cached(plan, day))
                if valid:
                    real[day] = min(valid, key=lambda o: o.fare_per_pax)
        except _BadInput as error:
            return {"error": str(error)}
        except PortalUnavailable:
            return {"error": PORTAL_DOWN}
        estimates = self._estimates(first, [d for d in span if d not in real])
        out = []
        for day in span:
            row = {"date": day.isoformat(), "price_per_person": None, "source": None, "low": None, "high": None}
            if day in real:
                row |= {"price_per_person": real[day].fare_per_pax, "source": source_label(real[day], self.clock())}
            elif day in estimates:
                low, typical, high = estimates[day]
                row |= {"price_per_person": typical, "source": ESTIMATE_LABEL, "low": low, "high": high}
            out.append(row)
        best = min(real, key=lambda d: real[d].fare_per_pax) if real else None
        return {"route": f"{first.origin}-{first.dest}", **_cities(first), "days": out,
                "cheapest_real_date": best.isoformat() if best else None,
                "note": "Estimates are predicted from recorded searches, not bookable fares. Days with no "
                        "source have neither a cached fare nor enough data to predict."}

    def _estimates(self, plan: SearchPlan, days: list[date]) -> dict[date, tuple[int, int, int]]:
        """Predicted (low, typical, high) at the agency's price, in one portal call; none if unpriced."""
        if self.estimator is None:
            return {}
        today = self.clock().date()
        found = {d: e for d in days if (e := self.estimator.estimate(plan.origin, plan.dest, d, today))}
        if not found:
            return {}
        items = [PriceItem(supplier=e.supplier, amount=float(v)) for e in found.values()
                 for v in (e.low, e.typical, e.high)]
        try:
            priced = self.client.price(self.agent.token, items)
        except PortalUnavailable:
            return {}  # never show an estimate the agency's prices were not applied to
        out = {}
        for k, day in enumerate(found):
            three = priced[3 * k:3 * k + 3]
            if all(p.allowed and p.price is not None for p in three):
                out[day] = tuple(round_up_rupees(p.price) for p in three)
        return out

    def fare_rules_search(self, query: str, carrier: str | None = None) -> dict:
        if self.rules is None:
            return {"error": "Fare rules are not loaded on this server."}
        hits = self.rules(str(query), str(carrier).upper() if carrier else None, 4)
        return {"passages": [{"id": h.passage.passage_id, "title": h.passage.title,
                              "airlines": list(h.passage.carriers), "text": h.passage.text[:RULE_TEXT_CHARS]}
                             for h in hits]}

    # --- for the model -------------------------------------------------------------------------------

    def call(self, name: str, arguments: dict) -> dict:
        """Run a tool by name with the model's arguments; a wrong name or argument is an error result."""
        tool = getattr(self, name, None) if name in _TOOL_NAMES else None
        if tool is None:
            return {"error": f"unknown tool {name!r}; use one of {sorted(_TOOL_NAMES)}"}
        try:
            return tool(**arguments)
        except (TypeError, ValueError) as error:
            return {"error": f"bad arguments for {name}: {error}"}

    @staticmethod
    def specs() -> list[dict]:
        """The tools as OpenAI-style function schemas."""
        route = {"origin": {"type": "string", "description": "where the flight leaves from: the city or airport "
                                                               "name as the agent wrote it, or a 3-letter code"},
                 "dest": {"type": "string", "description": "where the flight goes to: the city or airport name "
                                                             "as the agent wrote it, or a 3-letter code"}}
        party = {"adults": {"type": "integer", "minimum": 1, "maximum": 9},
                 "children": {"type": "integer", "minimum": 0, "maximum": 9},
                 "infants": {"type": "integer", "minimum": 0, "maximum": 9}}
        day = {"date": {"type": "string", "description": "the travel date as the agent wrote it ('tomorrow', "
                                                         "'next Friday', '3 Dec') or YYYY-MM-DD; do not convert it"}}

        def spec(name, description, properties, required):
            return {"type": "function", "function": {"name": name, "description": description, "parameters": {
                "type": "object", "properties": properties, "required": required}}}

        return [
            spec("search_fares", "Find flight fares for one route and date at this agency's prices. Uses the "
                 "portal cache, then live Fixed Departures, then the other suppliers. Returns only offers that "
                 "satisfy the conditions given.",
                 route | day | party | {
                     "max_price_per_person": {"type": "integer", "description": "budget per person in INR"},
                     "baggage_kg": {"type": "integer", "description": "minimum checked baggage in kg"},
                     "airline": {"type": "string", "description": "2-character airline code, e.g. 6E"}},
                 ["origin", "dest", "date"]),
            spec("compare_suppliers", "Compare suppliers for one route and date: the cheapest option of each "
                 "airline, and the same flight in the same cabin sold by several suppliers with the saving.",
                 route | day | party, ["origin", "dest", "date"]),
            spec("fare_calendar", "Cheapest fare per day for up to 14 days from a start date: cached fares "
                 "where they exist, predicted fares (marked as estimates) elsewhere. Runs no live search.",
                 route | {"start_date": {"type": "string", "description": "the first day as the agent wrote it "
                                                                         "('tomorrow', '3 Dec') or YYYY-MM-DD"},
                          "days": {"type": "integer", "minimum": 1, "maximum": MAX_CALENDAR_DAYS},
                          "adults": party["adults"]},
                 ["origin", "dest", "start_date"]),
            spec("fare_rules_search", "Search the airlines' fare rules (refunds, date changes, penalties, "
                 "baggage). Answer only from the passages returned.",
                 {"query": {"type": "string"},
                  "carrier": {"type": "string", "description": "2-character airline code, optional"}},
                 ["query"]),
        ]


_TOOL_NAMES = {"search_fares", "compare_suppliers", "fare_calendar", "fare_rules_search"}
