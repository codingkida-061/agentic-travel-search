"""Travel dates as agents write them: 12OCT, 12 oct, 12-Oct, 12/10, 2026-10-12."""

from __future__ import annotations

import re
from datetime import date

MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
MONTH_NUMBER = {name: number for number, name in enumerate(MONTHS, start=1)}

_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DAY_MONTH_NAME = re.compile(r"\b(\d{1,2})\s*-?\s*(" + "|".join(MONTHS) + r")[A-Z]*\b", re.IGNORECASE)
_DAY_SLASH_MONTH = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2}|\d{4}))?\b")


def next_occurrence(day: int, month: int, as_of: date) -> date | None:
    """The first date with this day and month on or after `as_of`. None if the day doesn't exist."""
    for year in (as_of.year, as_of.year + 1):
        try:
            candidate = date(year, month, day)
        except ValueError:
            return None
        if candidate >= as_of:
            return candidate
    return None


def parse_travel_date(text: str, as_of: date) -> date | None:
    """First travel date found in `text`. Dates without a year resolve to the next occurrence."""
    if match := _ISO.search(text):
        try:
            return date(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            return None
    if match := _DAY_MONTH_NAME.search(text):
        return next_occurrence(int(match[1]), MONTH_NUMBER[match[2].upper()], as_of)
    if match := _DAY_SLASH_MONTH.search(text):
        day, month, year = int(match[1]), int(match[2]), match[3]
        if year is None:
            return next_occurrence(day, month, as_of)
        full_year = int(year) + 2000 if len(year) == 2 else int(year)
        try:
            return date(full_year, month, day)
        except ValueError:
            return None
    return None


def to_gds(value: date) -> str:
    """2026-10-12 -> 12OCT, the way GDS terminals write dates."""
    return f"{value.day:02d}{MONTHS[value.month - 1]}"
