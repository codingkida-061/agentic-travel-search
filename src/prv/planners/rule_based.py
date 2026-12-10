"""Rule-based planner: the classic non-AI baseline for RQ3, built from regular expressions.

It turns a shorthand query into a SearchPlan without any language model. The fine-tuned planner
must beat this to justify itself.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from datetime import date

from prv.normalize.airports import AirportResolver, default_resolver
from prv.normalize.dates import parse_travel_date
from prv.normalize.quantities import parse_baggage_kg, parse_budget_per_pax, parse_pax
from prv.schema import Pax, PlanType, SearchPlan

GROUP_SIZE = 10  # parties of 10+ are group bookings and need composite handling

_AGENCY = re.compile(r"\bAG\d{4,6}\b", re.IGNORECASE)
_POLICY = re.compile(
    r"\b(fees?|rules?|polic(?:y|ies)|canx|cancel\w*|refund\w*|change\s+fee|visa|allowance|penalt(?:y|ies)|"
    r"no[- ]?show|date\s+change)\b",
    re.IGNORECASE,
)
# Topics only a question names ("canx policy", "fare rules", "baggage allowance"): a routed query that
# names one asks about the fare too, with or without "?". Attribute words ("refundable", "30kg
# allowance needed", "no penalty", "change fee ok") describe the wanted fare and stay a fare query.
_POLICY_QUESTION = re.compile(
    r"\b(?:polic(?:y|ies)|rules?|no[- ]?show|(?:canx|cancel\w*)\s+(?:fees?|charges?|penalt(?:y|ies))"
    r"|(?<!\bno\s)penalt(?:y|ies)"
    r"|(?<!kg\s)(?:baggage|bag|luggage|cabin)\s+allowance(?!\s+(?:needed|required|reqd|req|must)\b))\b",
    re.IGNORECASE,
)
_COMPOSITE = re.compile(r"\b(split|alternative|otherwise|else|if\s+(?:sold\s+out|full|not\s+available))\b",
                        re.IGNORECASE)
# Lookaheads so every adjacent pair is tried: a plain finditer would let "pax DEL" swallow the
# DEL of "DEL-BOM". Pairs joined by an explicit separator are tried before space-separated ones.
_ROUTE_EXPLICIT = re.compile(r"(?=\b([A-Za-z]{3})\s*(?:-|/|>|\s+to\s+)\s*([A-Za-z]{3})\b)")
_ROUTE_SPACED = re.compile(r"(?=\b([A-Za-z]{3})\s+([A-Za-z]{3})\b)")
# City names: each " to " is tried with up to three words on either side, kept within the clause (no
# digits or punctuation) and cut at a stopover or list word, shortest names first, so "Dubai via
# Doha" resolves "Dubai" before the fuzzy resolver can pick the stopover. A " to " that follows
# "from <city>" is tried first: in "need to fly from Delhi to Dubai" the first " to " is English.
_TO = re.compile(r"\s+to\s+", re.IGNORECASE)
_FROM_CITY = re.compile(r"\bfrom\s+((?:[A-Za-z]+\s+){0,2}[A-Za-z]+)\s*$", re.IGNORECASE)
_CLAUSE_BREAK = re.compile(r"[^A-Za-z ]|\b(?:via|then|and|or)\b", re.IGNORECASE)
MAX_CITY_WORDS = 3
# GDS habit of gluing the city pair: DELDXB. Accepted only when both halves are served airports.
_ROUTE_GLUED = re.compile(r"\b([A-Za-z]{3})([A-Za-z]{3})\b")
# A flex window counts days or weeks. "flexible 2 pax", "+/- 2 hrs", "+/- 5 kg", "flexible 2 stops":
# a number followed by a passenger word or another unit is not a date window.
_NOT_FLEX = (r"(?!\s*(?:PAX|PEOPLE|PERSONS?|TRAVELL?ERS?|SEATS?|ADT|ADULTS?|CHD|CHILD(?:REN)?|KIDS?|INF|INFANTS?"
             r"|H|HRS?|HOURS?|MINS?|MINUTES?|KGS?|KILOS?|LBS?|PCS?|STOPS?|K|L)\b)")
_FLEX_UNIT = r"(DAYS?|D|WEEKS?|WKS?|W)"
_FLEX = re.compile(
    r"(?:(?:\+/-|±|\+-)\s*|\bflex(?:ible)?\s*)(\d{1,2})\s*" + _FLEX_UNIT + r"?\b" + _NOT_FLEX
    + r"|\b(?:move|shift)\s+by\s+(\d{1,2})\s*" + _FLEX_UNIT + r"\b"
    + r"|\b(\d{1,2})\s*" + _FLEX_UNIT + r"\s+flex(?:ible)?\b",
    re.IGNORECASE,
)
MAX_FLEX_DAYS = 7
_BAG_K = re.compile(r"\bBAG(?:S|GAGE)?\s*(\d{1,2})\s*K\b", re.IGNORECASE)
# Airline phrasings: "EK only", "only EK", "on EK" (upper case only: "on it" is not a carrier), "/EK".
_AIRLINE = (
    re.compile(r"\b([A-Z0-9]{2})\s+ONLY\b", re.IGNORECASE),
    re.compile(r"\bONLY\s+([A-Z0-9]{2})\b", re.IGNORECASE),
    re.compile(r"\b(?i:on)\s+([A-Z0-9]{2})\b"),
    re.compile(r"(?<![A-Za-z0-9+])/([A-Z0-9]{2})\b", re.IGNORECASE),
)
# Two-character words agents write before or after "only" that are units, times or plain English.
# Used only when no set of known airline codes is given.
_NOT_AIRLINES = frozenset({
    "KG", "LB", "AM", "PM", "OK", "PX", "HR", "HH", "MM",
    "AN", "AS", "AT", "BE", "BY", "DO", "GO", "IF", "IN", "IS", "IT", "ME", "MY", "NO", "OF", "ON",
    "OR", "SO", "TO", "UP", "US", "WE",
    # one-way, round trip, non-stop, per person, baggage piece, economy, hand baggage
    "OW", "RT", "NS", "PP", "PC", "EC", "HB",
})
# "5k only", "MAX 4.5K ONLY": a digit plus K (thousand) or L (lakh) is an amount, not a carrier.
_AMOUNT = re.compile(r"\d[KL]", re.IGNORECASE)
_EARLIEST = re.compile(r"\b(earliest|first\s+available|soonest)\b", re.IGNORECASE)


class PlanningError(ValueError):
    """The query could not be turned into a valid plan."""


class RuleBasedPlanner:
    """Regex planner. `airlines`, when given, is the set of carrier codes an airline filter may use
    (for example the airlines in the world's flights table); without it, two-character units, times
    and English words (KG, AM, PM, OK, ...) are refused as carriers instead."""

    def __init__(self, served_airports: Collection[str], as_of: date,
                 resolver: AirportResolver | None = None, airlines: Collection[str] | None = None) -> None:
        self.served = set(served_airports)
        self.as_of = as_of
        self.resolver = resolver or default_resolver()
        self.airlines = {code.upper() for code in airlines} if airlines is not None else None

    def plan(self, query: str) -> SearchPlan:
        if match := _AGENCY.search(query):
            return SearchPlan(type=PlanType.PERSONALISED, agency_id=match[0].upper())

        # Route and date first: a fare query that mentions "refundable" or "date change" is still a
        # fare query. Only a query with no route or date is a pure policy question.
        route = self._route(query)
        travel_date = parse_travel_date(query, self.as_of)
        policy = _POLICY.search(query) is not None
        if route is None or travel_date is None:
            if policy:
                return SearchPlan(type=PlanType.POLICY, question=query.strip())
            raise PlanningError(f"no route or date found in: {query!r}")
        fare = SearchPlan(
            type=PlanType.FARE, origin=route[0], dest=route[1], date=travel_date,
            date_flex_days=self._flex(query), pax=parse_pax(query) or Pax(adt=1),
            max_price_per_pax=parse_budget_per_pax(query), baggage_kg=self._baggage(query),
            airline=self._airline(query), sort="departure" if _EARLIEST.search(query) else "price",
        )
        # "DEL-DXB 12OCT EK canx fee?" and "EK canx policy DEL-DXB 12OCT" ask about the fare they describe.
        if (policy and "?" in query) or _POLICY_QUESTION.search(query):
            return SearchPlan(type=PlanType.COMPOSITE,
                              steps=[fare, SearchPlan(type=PlanType.POLICY, question=query.strip())])
        if _COMPOSITE.search(query) or fare.pax.seats >= GROUP_SIZE:
            return SearchPlan(type=PlanType.COMPOSITE, steps=[fare])
        return fare

    def find_route(self, query: str) -> tuple[str, str] | None:
        """The (origin, dest) the query names, if any, whether or not it also names a date."""
        return self._route(query)

    def mentions_route(self, query: str) -> bool:
        """True when the query names a route, even one with an airport the resolver does not know
        ("DEL-LMU"): such a query is a new request, never a follow-up to an earlier one."""
        return self.find_route(query) is not None or _ROUTE_EXPLICIT.search(query) is not None

    def _route(self, query: str) -> tuple[str, str] | None:
        for pattern in (_ROUTE_EXPLICIT, _ROUTE_SPACED):
            for match in pattern.finditer(query):
                if pair := self._pair(match[1], match[2]):
                    return pair
        for match in _ROUTE_GLUED.finditer(query):
            origin, dest = match[1].upper(), match[2].upper()
            if origin in self.served and dest in self.served and origin != dest:
                return origin, dest
        tos = sorted(_TO.finditer(query), key=lambda match: not _FROM_CITY.search(query[:match.start()]))
        for match in tos:
            if from_city := _FROM_CITY.search(query[:match.start()]):
                before = from_city[1].split()
            else:
                before = _CLAUSE_BREAK.split(query[:match.start()])[-1].split()
            after = _CLAUSE_BREAK.split(query[match.end():])[0].split()
            for n_before in range(1, min(len(before), MAX_CITY_WORDS) + 1):
                for n_after in range(1, min(len(after), MAX_CITY_WORDS) + 1):
                    if pair := self._pair(" ".join(before[-n_before:]), " ".join(after[:n_after])):
                        return pair
        return None

    def _pair(self, origin_text: str, dest_text: str) -> tuple[str, str] | None:
        origin = self.resolver.to_code(origin_text, allowed=self.served)
        dest = self.resolver.to_code(dest_text, allowed=self.served)
        return (origin, dest) if origin and dest and origin != dest else None

    @staticmethod
    def _flex(query: str) -> int:
        for match in _FLEX.finditer(query):
            groups = match.groups()
            number, unit = next((groups[i], groups[i + 1]) for i in range(0, len(groups), 2) if groups[i])
            if unit is None and len(number) > 1:
                continue  # "dates flexible 12 Oct": a bare two-digit number is a day of the month
            days = int(number) * (7 if unit and unit[0] in "Ww" else 1)
            return min(days, MAX_FLEX_DAYS)
        return 0

    @staticmethod
    def _baggage(query: str) -> int | None:
        if (kg := parse_baggage_kg(query)) is not None:
            return kg
        match = _BAG_K.search(query)  # GDS "BAG 30K"
        return int(match[1]) if match else None

    def _airline(self, query: str) -> str | None:
        for pattern in _AIRLINE:
            for match in pattern.finditer(query):
                code = match[1].upper()
                if code.isdigit() or _AMOUNT.fullmatch(code):
                    continue
                if (code in self.airlines) if self.airlines is not None else (code not in _NOT_AIRLINES):
                    return code
        return None
