"""Passengers, baggage and budget as agents write them."""

from __future__ import annotations

import re

from prv.schema import Pax

_PAX_TYPED = re.compile(
    r"\b(\d{1,2})\s*(ADT|ADULTS?|CHD|CNN|CHILD|CHILDREN|KIDS?|INF|INFANTS?)\b", re.IGNORECASE
)
_PAX_ANY = re.compile(r"\b(\d{1,3})\s*(?:PAX|PEOPLE|PERSONS?|TRAVELL?ERS?|SEATS?)\b", re.IGNORECASE)
_BAGGAGE = re.compile(r"\b(\d{1,2})\s*(?:KG|KGS|KILOS?)\b", re.IGNORECASE)
_BUDGET = re.compile(
    r"(?:UNDER|BELOW|MAX|MAXIMUM|UPTO|UP\s+TO|WITHIN|BUDGET|<=?)\s*(?:RS\.?|INR|₹)?\s*"
    r"(\d+(?:\.\d+)?)\s*(K|L|LAKH|LAC)?\b"
    # "max 2 pax", "max 30kg", "max 3 days" count people, bags or days, not rupees.
    r"(?!\s*(?:PAX|PEOPLE|PERSONS?|SEATS?|ADT|ADULTS?|CHILD|CHILDREN|KGS?|KILOS?|DAYS?)\b)",
    re.IGNORECASE,
)
MIN_PLAUSIBLE_FARE = 500  # anything cheaper per passenger is not a budget

_PAX_KIND = {"ADT": "adt", "ADULT": "adt", "ADULTS": "adt",
             "CHD": "chd", "CNN": "chd", "CHILD": "chd", "CHILDREN": "chd", "KID": "chd", "KIDS": "chd",
             "INF": "inf", "INFANT": "inf", "INFANTS": "inf"}


def parse_pax(text: str) -> Pax | None:
    """4ADT 1CHD -> Pax(adt=4, chd=1). '6 pax' counts as adults. None if no party size is given."""
    counts = {"adt": 0, "chd": 0, "inf": 0}
    typed = _PAX_TYPED.findall(text)
    for number, kind in typed:
        counts[_PAX_KIND[kind.upper()]] += int(number)
    if typed:
        return Pax(**counts)
    if match := _PAX_ANY.search(text):
        return Pax(adt=int(match[1]))
    return None


def parse_baggage_kg(text: str) -> int | None:
    """'with 30kg' -> 30."""
    match = _BAGGAGE.search(text)
    return int(match[1]) if match else None


def parse_budget_per_pax(text: str) -> int | None:
    """'under 15k' -> 15000, 'max 1.2L' -> 120000, '<=18000' -> 18000. None if no plausible budget."""
    for match in _BUDGET.finditer(text):
        value = float(match[1])
        unit = (match[2] or "").upper()
        if unit == "K":
            value *= 1_000
        elif unit in {"L", "LAKH", "LAC"}:
            value *= 100_000
        if value >= MIN_PLAUSIBLE_FARE:
            return round(value)
    return None
