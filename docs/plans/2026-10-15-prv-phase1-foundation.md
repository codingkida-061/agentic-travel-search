# Plan-Retrieve-Verify, Phase 1 (Foundation) Implementation Plan

> **For Antigravity:** REQUIRED WORKFLOW: Use `.agent/workflows/execute-plan.md` to execute this plan in single-flow mode.

**Goal:** Build the deterministic foundation of the thesis pipeline: the SearchPlan schema, shorthand normalisers, a reproducible world snapshot, the fare-search tool, the hard-constraint verifier, the rule-based planner baseline and the constrained-fare part of TravelSearchBench.

**Architecture:** A `src/`-layout Python package `prv`. The world is one SQLite file snapshotted from the agency-recommender database, with deterministic fare attributes added. The fare tool only retrieves (route + date window); the verifier alone decides whether a flight satisfies a plan, so later experiments can measure the verifier's effect. Benchmark gold answers come from running that same tool + verifier on the true plan (the oracle).

**Tech Stack:** Python 3.12, uv, pydantic 2, SQLAlchemy 2 (reading the source database), sqlite3 (the world), rapidfuzz, pytest, ruff.

**Design reference:** `docs/plans/2026-10-15-agentic-travel-search-design.md` (sections 4.1–4.4, 5).

**Verified:** every code block below was run in a scratch copy before this plan was written: 68 tests pass and `ruff check .` is clean. Two bugs found during that dry run are already fixed in the code here (see the notes in Tasks 5 and 8).

---

## Conventions

- Project root: `E:\ATS\gt-agentic-travel-search` (git repo, branch `main`, design doc already committed).
- Run every command from the project root. If another project's virtualenv is active in the shell, run `deactivate` first (uv warns about a mismatched `VIRTUAL_ENV`).
- One commit per task. Track progress in `docs/plans/task.md`.
- Never put database passwords in files. Task 10 reads the source database URL from an environment variable.


### Task 1: Project scaffold

Creates the package, dev tools and the reference data copied from the Flyer Service (airport list, city aliases, preferred airports).

**Files:**
- Create: `pyproject.toml`
- Create: `src/prv/__init__.py`
- Create: `src/prv/normalize/__init__.py`, `src/prv/planners/__init__.py`, `src/prv/world/__init__.py`, `src/prv/tools/__init__.py`, `src/prv/verify/__init__.py`, `src/prv/bench/__init__.py` (all empty)
- Create: `data/reference/airports.csv`, `data/reference/city_aliases.json`, `data/reference/preferred_airports.json` (copied)
- Test: `tests/test_smoke.py`

**Step 1: Write the failing test**

`tests/test_smoke.py`

```python
import prv


def test_package_imports_and_finds_reference_data():
    assert prv.__version__ == "0.1.0"
    assert (prv.REFERENCE_DIR / "airports.csv").exists()
```

**Step 2: Run the test to verify it fails**

Run: `uv run --with pytest pytest tests/test_smoke.py -v`
Expected: FAIL (no `pyproject.toml` yet, or `ModuleNotFoundError: No module named 'prv'`)

**Step 3: Write the minimal implementation**

`pyproject.toml`

```toml
[project]
name = "prv"
version = "0.1.0"
description = "Plan-Retrieve-Verify: constraint-verified agentic RAG for B2B travel search problems"
requires-python = ">=3.12,<3.13"
dependencies = [
    "pydantic>=2.10",
    "sqlalchemy>=2.0",
    "psycopg[binary]>=3.2",
    "rapidfuzz>=3.10",
]

[dependency-groups]
dev = [
    "pytest>=8.3",
    "ruff>=0.8",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/prv"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 110
```

`src/prv/__init__.py`

```python
"""Plan-Retrieve-Verify: constraint-verified agentic RAG for B2B travel search problems."""

from pathlib import Path

__version__ = "0.1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
```

Create the empty sub-package files and copy the reference data:

```bash
mkdir -p src/prv/{normalize,planners,world,tools,verify,bench} tests data/reference
touch src/prv/{normalize,planners,world,tools,verify,bench}/__init__.py
cp /e/pythonProject/Flyer-services/app/data/{airports.csv,city_aliases.json,preferred_airports.json} data/reference/
uv sync
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_smoke.py -v`
Expected: 1 passed

**Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/prv data/reference tests/test_smoke.py
git commit -m "chore: scaffold prv package with reference data" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 2: SearchPlan schema

The typed contract every component shares: `PlanType`, `Pax`, `SearchPlan`, `FlightOption`, `ConstraintCheck`. The schema rejects incomplete plans (a fare plan without a date) at construction time.

**Files:**
- Create: `src/prv/schema.py`
- Test: `tests/test_schema.py`

**Step 1: Write the failing test**

`tests/test_schema.py`

```python
from datetime import date

import pytest
from pydantic import ValidationError

from prv.schema import Pax, PlanType, SearchPlan


def test_fare_plan_round_trips_through_json():
    plan = SearchPlan(
        type=PlanType.FARE, origin="DEL", dest="DXB", date=date(2026, 10, 12),
        pax=Pax(adt=4), baggage_kg=30,
    )
    again = SearchPlan.model_validate_json(plan.model_dump_json())
    assert again == plan
    assert again.pax.seats == 4


def test_fare_plan_requires_route_and_date():
    with pytest.raises(ValidationError, match="origin, dest and date"):
        SearchPlan(type=PlanType.FARE, origin="DEL")


def test_airport_codes_must_be_three_capital_letters():
    with pytest.raises(ValidationError):
        SearchPlan(type=PlanType.FARE, origin="del", dest="DXB", date=date(2026, 10, 12))


def test_infants_sit_on_laps_and_need_an_adult():
    assert Pax(adt=2, inf=1).seats == 2
    with pytest.raises(ValidationError, match="infant"):
        Pax(adt=1, inf=2)


def test_other_plan_types_need_their_own_field():
    with pytest.raises(ValidationError, match="question"):
        SearchPlan(type=PlanType.POLICY)
    with pytest.raises(ValidationError, match="agency_id"):
        SearchPlan(type=PlanType.PERSONALISED)
    with pytest.raises(ValidationError, match="step"):
        SearchPlan(type=PlanType.COMPOSITE)
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_schema.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.schema'`

**Step 3: Write the minimal implementation**

`src/prv/schema.py`

```python
"""Typed objects that flow through the Plan-Retrieve-Verify pipeline."""

from __future__ import annotations

from datetime import date as Date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

IATA_AIRPORT = r"^[A-Z]{3}$"
IATA_AIRLINE = r"^[A-Z0-9]{2}$"


class PlanType(str, Enum):
    FARE = "fare"
    POLICY = "policy"
    PERSONALISED = "personalised"
    COMPOSITE = "composite"


class Pax(BaseModel):
    adt: int = Field(default=1, ge=0, le=99)
    chd: int = Field(default=0, ge=0, le=99)
    inf: int = Field(default=0, ge=0, le=99)

    @property
    def seats(self) -> int:
        """Seats needed. Infants travel on an adult's lap."""
        return self.adt + self.chd

    @model_validator(mode="after")
    def _valid_party(self) -> Pax:
        if self.adt + self.chd == 0:
            raise ValueError("a party needs at least one adult or child")
        if self.inf > self.adt:
            raise ValueError("each infant needs an accompanying adult")
        return self


class SearchPlan(BaseModel):
    """What the planner understood from a query. Every later step works from this."""

    type: PlanType
    origin: str | None = Field(default=None, pattern=IATA_AIRPORT)
    dest: str | None = Field(default=None, pattern=IATA_AIRPORT)
    date: Date | None = None
    date_flex_days: int = Field(default=0, ge=0, le=7)
    pax: Pax = Field(default_factory=Pax)
    max_price_per_pax: int | None = Field(default=None, gt=0)
    baggage_kg: int | None = Field(default=None, gt=0)
    airline: str | None = Field(default=None, pattern=IATA_AIRLINE)
    sort: Literal["price", "departure"] = "price"
    agency_id: str | None = None
    question: str | None = None
    steps: list[SearchPlan] = Field(default_factory=list)

    @model_validator(mode="after")
    def _required_fields_for_type(self) -> SearchPlan:
        if self.type is PlanType.FARE and not (self.origin and self.dest and self.date):
            raise ValueError("a fare plan needs origin, dest and date")
        if self.type is PlanType.POLICY and not self.question:
            raise ValueError("a policy plan needs a question")
        if self.type is PlanType.PERSONALISED and not self.agency_id:
            raise ValueError("a personalised plan needs an agency_id")
        if self.type is PlanType.COMPOSITE and not self.steps:
            raise ValueError("a composite plan needs at least one step")
        return self


class FlightOption(BaseModel):
    """One bookable departure, as returned by the fare search tool."""

    segment_id: int
    airline: str
    flight_number: str
    supplier: str
    origin: str
    dest: str
    flight_date: Date
    seats_left: int
    fare_per_pax: int
    baggage_kg: int
    refundable: bool
    fare_family: str

    @property
    def evidence_id(self) -> str:
        return f"flight:{self.segment_id}"


class ConstraintCheck(BaseModel):
    """Result of checking one constraint of a plan against one piece of evidence."""

    name: str
    passed: bool
    expected: str
    actual: str
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_schema.py -v`
Expected: 5 passed

**Step 5: Commit**

```bash
git add tests/test_schema.py src/prv/schema.py
git commit -m "feat: add SearchPlan schema" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 3: Shorthand date parser

Parses `12OCT`, `12 oct`, `3-Nov`, `25/12`, `2026-10-20`. Dates without a year resolve to the next occurrence on or after the world's as-of date, which is how agents mean them.

**Files:**
- Create: `src/prv/normalize/dates.py`
- Test: `tests/test_dates.py`

**Step 1: Write the failing test**

`tests/test_dates.py`

```python
from datetime import date

import pytest

from prv.normalize.dates import parse_travel_date, to_gds

AS_OF = date(2026, 10, 1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DEL-DXB 12OCT 4ADT", date(2026, 10, 12)),
        ("del dxb 12 oct 4 pax", date(2026, 10, 12)),
        ("bom bkk 3-Nov", date(2026, 11, 3)),
        ("JED 40 pax 15 May", date(2027, 5, 15)),  # May has passed this year -> next May
        ("ccu dac 25/12", date(2026, 12, 25)),
        ("on 2026-10-20 please", date(2026, 10, 20)),
        ("blr del 05/01/27", date(2027, 1, 5)),
        ("Find a flight on 14 October", date(2026, 10, 14)),
    ],
)
def test_parses_agent_date_formats(text, expected):
    assert parse_travel_date(text, AS_OF) == expected


def test_today_counts_as_upcoming():
    assert parse_travel_date("01OCT", AS_OF) == date(2026, 10, 1)


def test_returns_none_when_no_date_or_impossible_date():
    assert parse_travel_date("DEL-DXB cheapest", AS_OF) is None
    assert parse_travel_date("31FEB", AS_OF) is None


def test_does_not_mistake_pax_codes_for_months():
    assert parse_travel_date("4ADT 1CHD", AS_OF) is None


def test_gds_format():
    assert to_gds(date(2026, 3, 5)) == "05MAR"
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_dates.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.normalize.dates'`

**Step 3: Write the minimal implementation**

`src/prv/normalize/dates.py`

```python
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
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_dates.py -v`
Expected: 12 passed

**Step 5: Commit**

```bash
git add tests/test_dates.py src/prv/normalize/dates.py
git commit -m "feat: parse shorthand travel dates" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 4: Passengers, baggage and budget parsers

Parses `4ADT 1CHD`, `6 pax`, `30kg`, `under 15k`, `<=1.2L`. Budgets are per passenger.

**Files:**
- Create: `src/prv/normalize/quantities.py`
- Test: `tests/test_quantities.py`

**Step 1: Write the failing test**

`tests/test_quantities.py`

```python
import pytest

from prv.normalize.quantities import parse_baggage_kg, parse_budget_per_pax, parse_pax
from prv.schema import Pax


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DEL-DXB 12OCT 4ADT", Pax(adt=4)),
        ("2ADT 1CHD 1INF", Pax(adt=2, chd=1, inf=1)),
        ("del dxb 12 oct 6 pax", Pax(adt=6)),
        ("for 3 adults and 2 children", Pax(adt=3, chd=2)),
        ("JED group 40 pax", Pax(adt=40)),
    ],
)
def test_parses_party(text, expected):
    assert parse_pax(text) == expected


def test_no_party_size_gives_none():
    assert parse_pax("DEL-DXB 12OCT cheapest") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [("cheapest with 30kg", 30), ("need 25 KG bag", 25), ("35 kgs", 35), ("no bags", None)],
)
def test_parses_baggage(text, expected):
    assert parse_baggage_kg(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("under 15k", 15_000),
        ("max 18000", 18_000),
        ("budget Rs 12.5k", 12_500),
        ("<=1.2L", 120_000),
        ("upto ₹9000 per head", 9_000),
        ("cheapest", None),
    ],
)
def test_parses_budget(text, expected):
    assert parse_budget_per_pax(text) == expected
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_quantities.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.normalize.quantities'`

**Step 3: Write the minimal implementation**

`src/prv/normalize/quantities.py`

```python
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
    r"(\d+(?:\.\d+)?)\s*(K|L|LAKH|LAC)?\b",
    re.IGNORECASE,
)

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
    """'under 15k' -> 15000, 'max 1.2L' -> 120000, '<=18000' -> 18000."""
    match = _BUDGET.search(text)
    if not match:
        return None
    value = float(match[1])
    unit = (match[2] or "").upper()
    if unit == "K":
        value *= 1_000
    elif unit in {"L", "LAKH", "LAC"}:
        value *= 100_000
    return round(value)
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_quantities.py -v`
Expected: 16 passed

**Step 5: Commit**

```bash
git add tests/test_quantities.py src/prv/normalize/quantities.py
git commit -m "feat: parse passengers, baggage and budget" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 5: Airport resolver (ported from the Flyer Service)

Codes, city names, old names and close typos to IATA codes.

> **Dry-run finding (root cause, fixed here):** almost every common three-letter word (THE, FOR, PAX, MAX, NOV) is a real airport code somewhere in the world's 8,461 airports, so `to_code` takes an `allowed` set (the airports actually served). Also, `delhi` exists in the CSV only as `new delhi`; preferred airports are therefore merged into the name table. The fuzzy threshold stays at 90 as in the Flyer Service, so letter swaps such as `Dehli` (score 80) are rejected on purpose: a wrong airport is worse than none.

**Files:**
- Create: `src/prv/normalize/airports.py`
- Test: `tests/test_airports.py`

**Step 1: Write the failing test**

`tests/test_airports.py`

```python
import pytest

from prv.normalize.airports import default_resolver


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("DXB", "DXB"),
        ("dxb", "DXB"),
        ("Delhi", "DEL"),
        ("New Delhi", "DEL"),
        ("Bombay", "BOM"),
        ("Mumbaii", "BOM"),
        ("Hyderbad", "HYD"),
    ],
)
def test_resolves_codes_cities_aliases_and_typos(value, expected):
    assert default_resolver().to_code(value) == expected


def test_unknown_place_is_none_not_a_guess():
    assert default_resolver().to_code("Qwertyville") is None


def test_letter_swaps_are_rejected_by_the_precision_first_threshold():
    assert default_resolver().to_code("Dehli") is None


def test_common_words_are_airport_codes_somewhere_so_callers_must_restrict():
    resolver = default_resolver()
    assert resolver.is_code("PAX")  # a real airport code
    assert resolver.to_code("pax", allowed={"DEL", "DXB"}) is None
    assert resolver.to_code("dxb", allowed={"DEL", "DXB"}) == "DXB"
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_airports.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.normalize.airports'`

**Step 3: Write the minimal implementation**

`src/prv/normalize/airports.py`

```python
"""City names, old names and typos to IATA airport codes.

Ported from the Flyer Service (E:/pythonProject/Flyer-services/app/utils/airports.py) so that
Project 1's resolver is the one the thesis pipeline uses. The reference files in data/reference
are copied from that project.

Two lessons from testing:
- Almost every common three-letter word (THE, FOR, PAX, MAX, NOV...) is a real airport code
  somewhere in the world. Callers that scan free text must pass `allowed`, the airports actually
  served, or ordinary words become airports.
- The fuzzy threshold stays at 90 (as in the Flyer Service): a wrong airport is worse than none.
  Letter swaps such as "Dehli" score 80 and are deliberately rejected.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Collection
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

from prv import REFERENCE_DIR

MATCH_THRESHOLD = 90


class AirportResolver:
    def __init__(self, reference_dir: Path = REFERENCE_DIR) -> None:
        self.codes: set[str] = set()
        self.name_to_code: dict[str, str] = {}
        with open(reference_dir / "airports.csv", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = (row.get("iata_code") or "").strip().upper()
                city = (row.get("city") or "").strip().lower()
                if len(code) != 3:
                    continue
                self.codes.add(code)
                self.name_to_code.setdefault(city, code)
        self.aliases = self._load_json(reference_dir / "city_aliases.json")
        preferred = self._load_json(reference_dir / "preferred_airports.json")
        # Preferred airports win over the CSV (e.g. "delhi" is only "new delhi" in the CSV).
        self.name_to_code.update({name.lower(): code.upper() for name, code in preferred.items()})
        self.names = list(self.name_to_code)

    @staticmethod
    def _load_json(path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def is_code(self, value: str) -> bool:
        return value.strip().upper() in self.codes

    def to_code(self, value: str, allowed: Collection[str] | None = None) -> str | None:
        """IATA code for a code, city, alias or close misspelling.

        Returns None when nothing matches well, or when the match is not in `allowed`.
        """
        code = self._resolve(value.strip())
        if code is None or (allowed is not None and code not in allowed):
            return None
        return code

    def _resolve(self, value: str) -> str | None:
        if not value:
            return None
        if len(value) == 3 and value.upper() in self.codes:
            return value.upper()
        name = self.aliases.get(value.lower(), value.lower())
        if name in self.name_to_code:
            return self.name_to_code[name]
        match = process.extractOne(name, self.names, scorer=fuzz.WRatio)
        if match and match[1] >= MATCH_THRESHOLD:
            return self.name_to_code[match[0]]
        return None


@lru_cache(maxsize=1)
def default_resolver() -> AirportResolver:
    return AirportResolver()
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_airports.py -v`
Expected: 10 passed

**Step 5: Commit**

```bash
git add tests/test_airports.py src/prv/normalize/airports.py
git commit -m "feat: port airport resolver with served-airport restriction" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 6: World snapshot

`build_world` copies live flights, airports and agencies from the recommender database into one SQLite file and adds deterministic fare attributes (fare family, baggage, refundability, fare-rule link). The shared test fixture builds a tiny recommender-shaped source database, so tests never need Postgres.

**Files:**
- Create: `src/prv/world/build.py`
- Create: `src/prv/world/store.py`
- Test: `tests/conftest.py`
- Test: `tests/test_world.py`

**Step 1: Write the failing test**

`tests/conftest.py`

```python
"""A tiny recommender-shaped source database and the world built from it, shared by all tests."""

import sqlite3
from datetime import date, timedelta

import pytest

from prv.world.build import build_world
from prv.world.store import open_world

AS_OF = date(2026, 10, 1)

SOURCE_DDL = """
CREATE TABLE sim_meta (id INTEGER PRIMARY KEY, as_of DATE, seed INTEGER, scale TEXT, generated_at TEXT);
CREATE TABLE airports (iata TEXT PRIMARY KEY, name TEXT, city TEXT, state TEXT, country TEXT);
CREATE TABLE suppliers (id INTEGER PRIMARY KEY, code TEXT, name TEXT, supplier_type TEXT);
CREATE TABLE organizations (id INTEGER PRIMARY KEY, organization_code TEXT, display_name TEXT,
                            is_owner BOOLEAN, city TEXT, state TEXT);
CREATE TABLE flight_inventories (id INTEGER PRIMARY KEY, inventory_name TEXT, airline_iata TEXT,
    supplier_id INTEGER, origin_iata TEXT, dest_iata TEXT, flight_number TEXT, dep_time_local TEXT,
    base_fare NUMERIC, is_international BOOLEAN, is_active BOOLEAN, created_at TEXT);
CREATE TABLE flight_segments (id INTEGER PRIMARY KEY, inventory_id INTEGER, flight_date DATE, pnr TEXT,
    total_seats INTEGER, available_seats INTEGER, base_fare NUMERIC, tax NUMERIC, is_enabled BOOLEAN,
    created_at TEXT);
"""

# (inventory id, airline, supplier id, origin, dest, flight number, international, base fare)
INVENTORIES = [
    (1, "EK", 1, "DEL", "DXB", "EK511", 1, 14000),
    (2, "6E", 2, "DEL", "DXB", "6E1461", 1, 11000),
    (3, "AI", 1, "DEL", "BOM", "AI865", 0, 4500),
    (4, "SV", 1, "HYD", "JED", "SV745", 1, 22000),
]


def _make_source(path):
    con = sqlite3.connect(path)
    con.executescript(SOURCE_DDL)
    con.execute("INSERT INTO sim_meta VALUES (1, ?, 42, 'small', '2026-10-01T00:00:00')", (AS_OF.isoformat(),))
    con.executemany("INSERT INTO airports VALUES (?, ?, ?, NULL, ?)", [
        ("DEL", "Indira Gandhi Intl", "Delhi", "IN"), ("DXB", "Dubai Intl", "Dubai", "AE"),
        ("BOM", "CSMIA", "Mumbai", "IN"), ("HYD", "RGIA", "Hyderabad", "IN"),
        ("JED", "King Abdulaziz Intl", "Jeddah", "SA"),
    ])
    con.executemany("INSERT INTO suppliers VALUES (?, ?, ?, ?)", [
        (1, "AMADEUS", "Amadeus", "GDS"), (2, "INDIGO", "IndiGo direct", "LCC"),
    ])
    con.executemany("INSERT INTO organizations VALUES (?, ?, ?, ?, ?, ?)", [
        (1, "GT0001", "Owner", 1, "Delhi", "Delhi"), (2, "AG10001", "Malabar Tours", 0, "Kochi", "Kerala"),
    ])
    con.executemany(
        "INSERT INTO flight_inventories VALUES (?, ?, ?, ?, ?, ?, ?, '10:00', ?, ?, 1, '2026-06-01')",
        [(i, f"inv {i}", al, sup, o, d, fn, fare, intl) for i, al, sup, o, d, fn, intl, fare in INVENTORIES],
    )
    seg_id = 0
    rows = []
    for inv_id, *_rest, fare in INVENTORIES:
        for offset in range(-3, 15):  # 3 past days (must be excluded) + 14 future days
            seg_id += 1
            seats = (seg_id * 7) % 11  # 0..10, includes sold-out flights
            rows.append((seg_id, inv_id, (AS_OF + timedelta(days=offset)).isoformat(), None, 30, seats,
                         fare + (seg_id % 5) * 300, 1500, 1, "2026-06-01"))
    con.executemany(f"INSERT INTO flight_segments VALUES ({', '.join('?' * 10)})", rows)
    con.commit()
    con.close()


@pytest.fixture(scope="session")
def world_path(tmp_path_factory):
    base = tmp_path_factory.mktemp("world")
    source = base / "source.db"
    _make_source(source)
    out = base / "world.db"
    build_world(f"sqlite:///{source.as_posix()}", out, seed=7)
    return out


@pytest.fixture()
def world(world_path):
    conn = open_world(world_path)
    yield conn
    conn.close()
```

`tests/test_world.py`

```python
from datetime import date

from prv.world.build import fare_attributes
from prv.world.store import airport_city, served_airports, world_as_of


def test_world_keeps_only_future_flights(world):
    assert world_as_of(world) == date(2026, 10, 1)
    first = world.execute("SELECT MIN(flight_date) FROM flights").fetchone()[0]
    assert first > "2026-10-01"
    assert world.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 4 * 14


def test_world_has_airports_and_agencies_but_not_the_owner(world):
    assert served_airports(world) == {"DEL", "DXB", "BOM", "HYD", "JED"}
    assert airport_city(world, "DXB") == "Dubai"
    agencies = [row[0] for row in world.execute("SELECT agency_id FROM agencies")]
    assert agencies == ["AG10001"]


def test_fare_attributes_are_deterministic_and_consistent():
    a = fare_attributes(1, "EK", "AMADEUS", "GDS", True, seed=7)
    assert a == fare_attributes(1, "EK", "AMADEUS", "GDS", True, seed=7)
    assert a["refundable"] == (a["fare_family"] != "SAVER")
    assert a["fare_rule_doc"] == f"rule:AMADEUS:{a['fare_family']}"


def test_low_cost_carriers_get_less_baggage_than_full_service():
    for family_seed in range(50):
        full = fare_attributes(family_seed, "EK", "AMADEUS", "GDS", True, seed=1)
        low = fare_attributes(family_seed, "6E", "INDIGO", "LCC", True, seed=1)
        assert full["fare_family"] == low["fare_family"]
        assert low["baggage_kg"] < full["baggage_kg"]


def test_every_flight_has_a_price_and_baggage(world):
    bad = world.execute(
        "SELECT COUNT(*) FROM flights WHERE fare_per_pax <= 0 OR baggage_kg <= 0"
    ).fetchone()[0]
    assert bad == 0
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_world.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.world.build'`

**Step 3: Write the minimal implementation**

`src/prv/world/build.py`

```python
"""Build the thesis 'world': a single SQLite snapshot of live flights, airports and agencies.

The source is the agency-recommender database (PostgreSQL or SQLite). The snapshot adds fare
attributes the recommender does not have (fare family, baggage, refundability, fare-rule link),
generated deterministically so the benchmark is reproducible. One portable file also runs in Colab.

    uv run python -m prv.world.build --source-url "postgresql+psycopg://..." --out data/world.db
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, text

WORLD_DDL = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE airports (iata TEXT PRIMARY KEY, city TEXT NOT NULL, country TEXT);
CREATE TABLE agencies (agency_id TEXT PRIMARY KEY, name TEXT NOT NULL, city TEXT, state TEXT);
CREATE TABLE flights (
    segment_id    INTEGER PRIMARY KEY,
    inventory_id  INTEGER NOT NULL,
    airline       TEXT NOT NULL,
    flight_number TEXT NOT NULL,
    supplier      TEXT NOT NULL,
    supplier_type TEXT NOT NULL,
    origin        TEXT NOT NULL,
    dest          TEXT NOT NULL,
    flight_date   TEXT NOT NULL,
    dep_time      TEXT,
    seats_left    INTEGER NOT NULL,
    fare_per_pax  INTEGER NOT NULL,
    cabin         TEXT NOT NULL,
    fare_family   TEXT NOT NULL,
    baggage_kg    INTEGER NOT NULL,
    refundable    INTEGER NOT NULL,
    fare_rule_doc TEXT NOT NULL
);
CREATE INDEX flights_route_date ON flights (origin, dest, flight_date);
"""

FARE_FAMILIES = ("SAVER", "FLEX", "PLUS")
FAMILY_WEIGHTS = (0.5, 0.3, 0.2)
FAMILY_PRICE_FACTOR = {"SAVER": 1.00, "FLEX": 1.12, "PLUS": 1.25}
LOW_COST_AIRLINES = {"6E", "SG", "IX", "G9", "TR", "QP", "FZ", "AK", "OD", "J9"}
BAGGAGE_KG = {
    # (low_cost, international) -> kg per fare family
    (False, True): {"SAVER": 25, "FLEX": 30, "PLUS": 35},
    (True, True): {"SAVER": 20, "FLEX": 25, "PLUS": 30},
    (False, False): {"SAVER": 15, "FLEX": 25, "PLUS": 30},
    (True, False): {"SAVER": 15, "FLEX": 20, "PLUS": 25},
}


def fare_attributes(inventory_id: int, airline: str, supplier_code: str, supplier_type: str,
                    is_international: bool, seed: int) -> dict:
    """Fare family, baggage and refundability for one contract. Same inputs give the same output."""
    rng = random.Random(f"{seed}:{inventory_id}")
    family = rng.choices(FARE_FAMILIES, weights=FAMILY_WEIGHTS)[0]
    low_cost = supplier_type == "LCC" or airline in LOW_COST_AIRLINES
    return {
        "cabin": "Y",
        "fare_family": family,
        "baggage_kg": BAGGAGE_KG[(low_cost, bool(is_international))][family],
        "refundable": family != "SAVER",
        "fare_rule_doc": f"rule:{supplier_code}:{family}",
        "price_factor": FAMILY_PRICE_FACTOR[family],
    }


_SEGMENTS_SQL = text("""
    SELECT s.id AS segment_id, s.inventory_id, i.airline_iata AS airline, i.flight_number,
           sup.code AS supplier, sup.supplier_type, i.origin_iata AS origin, i.dest_iata AS dest,
           s.flight_date, i.dep_time_local AS dep_time, s.available_seats AS seats_left,
           s.base_fare + s.tax AS fare, i.is_international
    FROM flight_segments s
    JOIN flight_inventories i ON i.id = s.inventory_id
    JOIN suppliers sup ON sup.id = i.supplier_id
    WHERE s.is_enabled = :yes AND i.is_active = :yes AND s.flight_date > :as_of
    ORDER BY s.id
""")


def build_world(source_url: str, out_path: Path, seed: int = 7) -> dict[str, int]:
    """Snapshot the source database into a fresh SQLite world file. Returns row counts."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    engine = create_engine(source_url)
    with engine.connect() as src:
        as_of = str(src.execute(text("SELECT as_of FROM sim_meta ORDER BY id DESC LIMIT 1")).scalar())[:10]
        airports = src.execute(text("SELECT iata, city, country FROM airports")).all()
        agencies = src.execute(text(
            "SELECT organization_code, display_name, city, state FROM organizations "
            "WHERE is_owner = :no ORDER BY id"), {"no": False}).all()
        segments = src.execute(_SEGMENTS_SQL, {"yes": True, "as_of": as_of}).mappings().all()
    engine.dispose()

    flights = []
    for row in segments:
        attrs = fare_attributes(row["inventory_id"], row["airline"], row["supplier"], row["supplier_type"],
                                row["is_international"], seed)
        flights.append((
            row["segment_id"], row["inventory_id"], row["airline"], row["flight_number"], row["supplier"],
            row["supplier_type"], row["origin"], row["dest"], str(row["flight_date"])[:10], row["dep_time"],
            int(row["seats_left"]), round(float(row["fare"]) * attrs["price_factor"]), attrs["cabin"],
            attrs["fare_family"], attrs["baggage_kg"], int(attrs["refundable"]), attrs["fare_rule_doc"],
        ))

    with sqlite3.connect(out_path) as world:
        world.executescript(WORLD_DDL)
        world.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("as_of", as_of), ("seed", str(seed)), ("built_at", datetime.now().isoformat(timespec="seconds")),
        ])
        world.executemany("INSERT INTO airports VALUES (?, ?, ?)", [tuple(a) for a in airports])
        world.executemany("INSERT INTO agencies VALUES (?, ?, ?, ?)", [tuple(a) for a in agencies])
        world.executemany(f"INSERT INTO flights VALUES ({', '.join('?' * 17)})", flights)
    return {"airports": len(airports), "agencies": len(agencies), "flights": len(flights)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-url", required=True, help="SQLAlchemy URL of the recommender database")
    parser.add_argument("--out", type=Path, default=Path("data/world.db"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(build_world(args.source_url, args.out, args.seed))


if __name__ == "__main__":
    main()
```

`src/prv/world/store.py`

```python
"""Read-only access to a world snapshot."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path


def open_world(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def world_as_of(conn: sqlite3.Connection) -> date:
    value = conn.execute("SELECT value FROM meta WHERE key = 'as_of'").fetchone()[0]
    return date.fromisoformat(value)


def served_airports(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT origin FROM flights UNION SELECT dest FROM flights").fetchall()
    return {row[0] for row in rows}


def airport_city(conn: sqlite3.Connection, iata: str) -> str:
    row = conn.execute("SELECT city FROM airports WHERE iata = ?", (iata,)).fetchone()
    return row[0] if row else iata
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_world.py -v`
Expected: 5 passed

**Step 5: Commit**

```bash
git add tests/conftest.py tests/test_world.py src/prv/world/build.py src/prv/world/store.py
git commit -m "feat: build reproducible world snapshot" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 7: Fare search tool and hard-constraint verifier

The tool retrieves by route and date window only. The verifier checks route, date, seats, price, baggage and airline, names every failed constraint, and picks the best valid option.

**Files:**
- Create: `src/prv/tools/fare_search.py`
- Create: `src/prv/verify/constraints.py`
- Test: `tests/test_fare_search_and_verify.py`

**Step 1: Write the failing test**

`tests/test_fare_search_and_verify.py`

```python
from datetime import date

from prv.schema import FlightOption, Pax, PlanType, SearchPlan
from prv.tools.fare_search import search_fares, search_for_plan
from prv.verify.constraints import best_option, check_flight, failed_constraints, satisfies


def _plan(**kwargs) -> SearchPlan:
    base = {"type": PlanType.FARE, "origin": "DEL", "dest": "DXB", "date": date(2026, 10, 5)}
    base.update(kwargs)
    return SearchPlan(**base)


def _option(**kwargs) -> FlightOption:
    base = {"segment_id": 1, "airline": "EK", "flight_number": "EK511", "supplier": "AMADEUS",
            "origin": "DEL", "dest": "DXB", "flight_date": date(2026, 10, 5), "seats_left": 5,
            "fare_per_pax": 15000, "baggage_kg": 30, "refundable": True, "fare_family": "FLEX"}
    base.update(kwargs)
    return FlightOption(**base)


def test_search_returns_route_and_date_window_sorted_by_price(world):
    options = search_fares(world, "DEL", "DXB", date(2026, 10, 5), flex_days=1)
    assert options, "fixture has DEL-DXB flights every day"
    assert {o.flight_date for o in options} <= {date(2026, 10, 4), date(2026, 10, 5), date(2026, 10, 6)}
    assert all((o.origin, o.dest) == ("DEL", "DXB") for o in options)
    fares = [o.fare_per_pax for o in options]
    assert fares == sorted(fares)


def test_search_does_not_filter_constraints_that_is_the_verifiers_job(world):
    options = search_for_plan(world, _plan(pax=Pax(adt=9), date_flex_days=7))
    assert any(o.seats_left < 9 for o in options)


def test_every_set_constraint_gets_a_check_and_unset_ones_do_not():
    names = [c.name for c in check_flight(_plan(), _option())]
    assert names == ["route", "date", "seats"]
    names = [c.name for c in check_flight(_plan(max_price_per_pax=16000, baggage_kg=25, airline="EK"), _option())]
    assert names == ["route", "date", "seats", "price", "baggage", "airline"]


def test_failed_constraints_are_named():
    plan = _plan(pax=Pax(adt=6), max_price_per_pax=12000, baggage_kg=35)
    assert failed_constraints(plan, _option()) == ["seats", "price", "baggage"]
    assert not satisfies(plan, _option())


def test_date_flex_is_respected():
    assert not satisfies(_plan(), _option(flight_date=date(2026, 10, 6)))
    assert satisfies(_plan(date_flex_days=1), _option(flight_date=date(2026, 10, 6)))


def test_best_option_is_cheapest_valid_or_none():
    cheap_but_full = _option(segment_id=1, fare_per_pax=9000, seats_left=0)
    valid_dear = _option(segment_id=2, fare_per_pax=16000)
    valid_cheap = _option(segment_id=3, fare_per_pax=15500)
    plan = _plan(pax=Pax(adt=2))
    assert best_option(plan, [cheap_but_full, valid_dear, valid_cheap]).segment_id == 3
    assert best_option(_plan(pax=Pax(adt=50)), [valid_dear, valid_cheap]) is None
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_fare_search_and_verify.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.tools.fare_search'`

**Step 3: Write the minimal implementation**

`src/prv/tools/fare_search.py`

```python
"""Fare search worker: retrieves candidate flights for a route and date window.

Retrieval only. It does NOT filter by seats, price, baggage or airline; that is the verifier's
job. Keeping the two apart is what lets the experiments measure the verifier's effect.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

from prv.schema import FlightOption, SearchPlan

_COLUMNS = """segment_id, airline, flight_number, supplier, origin, dest, flight_date, seats_left,
              fare_per_pax, baggage_kg, refundable, fare_family"""
_ROUTE_WINDOW_SQL = f"""
    SELECT {_COLUMNS} FROM flights
    WHERE origin = ? AND dest = ? AND flight_date BETWEEN ? AND ?
    ORDER BY fare_per_pax, flight_date, segment_id
"""


def _to_option(row: sqlite3.Row | tuple) -> FlightOption:
    return FlightOption(
        segment_id=row[0], airline=row[1], flight_number=row[2], supplier=row[3], origin=row[4],
        dest=row[5], flight_date=date.fromisoformat(row[6]), seats_left=row[7], fare_per_pax=row[8],
        baggage_kg=row[9], refundable=bool(row[10]), fare_family=row[11],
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
```

`src/prv/verify/constraints.py`

```python
"""Hard-constraint verifier: checks every constraint of a plan against a candidate flight."""

from __future__ import annotations

from collections.abc import Iterable

from prv.schema import ConstraintCheck, FlightOption, SearchPlan


def check_flight(plan: SearchPlan, option: FlightOption) -> list[ConstraintCheck]:
    """One ConstraintCheck per constraint the plan actually sets."""
    checks = [
        ConstraintCheck(
            name="route", passed=(option.origin, option.dest) == (plan.origin, plan.dest),
            expected=f"{plan.origin}-{plan.dest}", actual=f"{option.origin}-{option.dest}",
        ),
        ConstraintCheck(
            name="date", passed=abs((option.flight_date - plan.date).days) <= plan.date_flex_days,
            expected=f"{plan.date} ±{plan.date_flex_days}d", actual=str(option.flight_date),
        ),
        ConstraintCheck(
            name="seats", passed=option.seats_left >= plan.pax.seats,
            expected=f">= {plan.pax.seats}", actual=str(option.seats_left),
        ),
    ]
    if plan.max_price_per_pax is not None:
        checks.append(ConstraintCheck(
            name="price", passed=option.fare_per_pax <= plan.max_price_per_pax,
            expected=f"<= {plan.max_price_per_pax}", actual=str(option.fare_per_pax),
        ))
    if plan.baggage_kg is not None:
        checks.append(ConstraintCheck(
            name="baggage", passed=option.baggage_kg >= plan.baggage_kg,
            expected=f">= {plan.baggage_kg}kg", actual=f"{option.baggage_kg}kg",
        ))
    if plan.airline is not None:
        checks.append(ConstraintCheck(
            name="airline", passed=option.airline == plan.airline,
            expected=plan.airline, actual=option.airline,
        ))
    return checks


def satisfies(plan: SearchPlan, option: FlightOption) -> bool:
    return all(check.passed for check in check_flight(plan, option))


def failed_constraints(plan: SearchPlan, option: FlightOption) -> list[str]:
    return [check.name for check in check_flight(plan, option) if not check.passed]


def valid_options(plan: SearchPlan, options: Iterable[FlightOption]) -> list[FlightOption]:
    return [option for option in options if satisfies(plan, option)]


def best_option(plan: SearchPlan, options: Iterable[FlightOption]) -> FlightOption | None:
    """The best option that satisfies every constraint, by the plan's sort order. None if none do."""
    valid = valid_options(plan, options)
    if not valid:
        return None
    if plan.sort == "departure":
        return min(valid, key=lambda o: (o.flight_date, o.fare_per_pax, o.segment_id))
    return min(valid, key=lambda o: (o.fare_per_pax, o.flight_date, o.segment_id))
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_fare_search_and_verify.py -v`
Expected: 6 passed

**Step 5: Commit**

```bash
git add tests/test_fare_search_and_verify.py src/prv/tools/fare_search.py src/prv/verify/constraints.py
git commit -m "feat: add fare search tool and constraint verifier" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 8: Rule-based planner (RQ3 baseline)

Regex-only planner: routes, dates, passengers, budget, baggage, flexibility, airline, sort order; policy and personalised detection; groups of 10+ and fallbacks become composite plans.

> **Dry-run finding (root cause, fixed here):** a plain `finditer` returns non-overlapping matches, so in `pls get the max 2 pax DEL-BOM` the pair `pax DEL` consumed `DEL` and `DEL-BOM` was never tried. The route patterns are lookaheads (every adjacent pair is tried) and explicit separators are tried before spaces.

**Files:**
- Create: `src/prv/planners/rule_based.py`
- Test: `tests/test_rule_planner.py`

**Step 1: Write the failing test**

`tests/test_rule_planner.py`

```python
from datetime import date

import pytest

from prv.planners.rule_based import PlanningError, RuleBasedPlanner
from prv.schema import Pax, PlanType

SERVED = {"DEL", "DXB", "BOM", "HYD", "JED", "SHJ"}


@pytest.fixture()
def planner():
    return RuleBasedPlanner(SERVED, as_of=date(2026, 10, 1))


def test_gds_style_fare_query(planner):
    plan = planner.plan("DEL-DXB 12OCT 4ADT cheapest with 30kg max 15k")
    assert plan.type is PlanType.FARE
    assert (plan.origin, plan.dest, plan.date) == ("DEL", "DXB", date(2026, 10, 12))
    assert plan.pax == Pax(adt=4)
    assert (plan.baggage_kg, plan.max_price_per_pax, plan.sort) == (30, 15000, "price")


def test_loose_style_with_flex_and_airline(planner):
    plan = planner.plan("del dxb 12 oct 2 pax EK only +/-1 earliest")
    assert (plan.origin, plan.dest, plan.date_flex_days, plan.airline) == ("DEL", "DXB", 1, "EK")
    assert plan.sort == "departure"


def test_plain_english_with_city_names(planner):
    plan = planner.plan("Find the cheapest flight from Delhi to Dubai on 14 October for 3 adults")
    assert (plan.origin, plan.dest, plan.date, plan.pax.adt) == ("DEL", "DXB", date(2026, 10, 14), 3)


def test_ordinary_three_letter_words_are_not_airports(planner):
    plan = planner.plan("pls get the max 2 pax DEL-BOM 20OCT")
    assert (plan.origin, plan.dest) == ("DEL", "BOM")


def test_policy_and_personalised_queries(planner):
    assert planner.plan("EK NDC saver canx fee after 72h?").type is PlanType.POLICY
    plan = planner.plan("what to offer ag10045 this wk")
    assert (plan.type, plan.agency_id) == (PlanType.PERSONALISED, "AG10045")


def test_groups_and_fallbacks_become_composite(planner):
    group = planner.plan("HYD-JED 15MAY 40 pax")
    assert group.type is PlanType.COMPOSITE
    assert group.steps[0].pax.adt == 40
    fallback = planner.plan("DEL-DXB 12OCT 2ADT if sold out try SHJ")
    assert fallback.type is PlanType.COMPOSITE


def test_unparseable_query_raises(planner):
    with pytest.raises(PlanningError):
        planner.plan("cheapest flight please")
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_rule_planner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.planners.rule_based'`

**Step 3: Write the minimal implementation**

`src/prv/planners/rule_based.py`

```python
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
_COMPOSITE = re.compile(r"\b(split|alternative|otherwise|else|if\s+(?:sold\s+out|full|not\s+available))\b",
                        re.IGNORECASE)
# Lookaheads so every adjacent pair is tried: a plain finditer would let "pax DEL" swallow the
# DEL of "DEL-BOM". Pairs joined by an explicit separator are tried before space-separated ones.
_ROUTE_EXPLICIT = re.compile(r"(?=\b([A-Za-z]{3})\s*(?:-|/|>|\s+to\s+)\s*([A-Za-z]{3})\b)")
_ROUTE_SPACED = re.compile(r"(?=\b([A-Za-z]{3})\s+([A-Za-z]{3})\b)")
_ROUTE_CITIES = re.compile(
    r"\bfrom\s+([A-Za-z][A-Za-z ]*?)\s+to\s+([A-Za-z][A-Za-z ]*?)(?=\s+(?:on|for|with|under|around|in)\b|[,.]|$)",
    re.IGNORECASE,
)
_FLEX = re.compile(r"(?:\+/-|±|\+-)\s*(\d)\s*(?:D|DAYS?)?\b|\bflex(?:ible)?\s*(\d)\b", re.IGNORECASE)
_AIRLINE_ONLY = re.compile(r"\b([A-Z0-9]{2})\s+ONLY\b", re.IGNORECASE)
_EARLIEST = re.compile(r"\b(earliest|first\s+available|soonest)\b", re.IGNORECASE)


class PlanningError(ValueError):
    """The query could not be turned into a valid plan."""


class RuleBasedPlanner:
    def __init__(self, served_airports: Collection[str], as_of: date,
                 resolver: AirportResolver | None = None) -> None:
        self.served = set(served_airports)
        self.as_of = as_of
        self.resolver = resolver or default_resolver()

    def plan(self, query: str) -> SearchPlan:
        if match := _AGENCY.search(query):
            return SearchPlan(type=PlanType.PERSONALISED, agency_id=match[0].upper())
        if _POLICY.search(query):
            return SearchPlan(type=PlanType.POLICY, question=query.strip())

        route = self._route(query)
        travel_date = parse_travel_date(query, self.as_of)
        if route is None or travel_date is None:
            raise PlanningError(f"no route or date found in: {query!r}")
        fare = SearchPlan(
            type=PlanType.FARE, origin=route[0], dest=route[1], date=travel_date,
            date_flex_days=self._flex(query), pax=parse_pax(query) or Pax(adt=1),
            max_price_per_pax=parse_budget_per_pax(query), baggage_kg=parse_baggage_kg(query),
            airline=self._airline(query), sort="departure" if _EARLIEST.search(query) else "price",
        )
        if _COMPOSITE.search(query) or fare.pax.seats >= GROUP_SIZE:
            return SearchPlan(type=PlanType.COMPOSITE, steps=[fare])
        return fare

    def _route(self, query: str) -> tuple[str, str] | None:
        for pattern in (_ROUTE_EXPLICIT, _ROUTE_SPACED):
            for match in pattern.finditer(query):
                origin = self.resolver.to_code(match[1], allowed=self.served)
                dest = self.resolver.to_code(match[2], allowed=self.served)
                if origin and dest and origin != dest:
                    return origin, dest
        if match := _ROUTE_CITIES.search(query):
            origin = self.resolver.to_code(match[1], allowed=self.served)
            dest = self.resolver.to_code(match[2], allowed=self.served)
            if origin and dest and origin != dest:
                return origin, dest
        return None

    @staticmethod
    def _flex(query: str) -> int:
        match = _FLEX.search(query)
        return min(int(match[1] or match[2]), 7) if match else 0

    @staticmethod
    def _airline(query: str) -> str | None:
        match = _AIRLINE_ONLY.search(query)
        return match[1].upper() if match else None
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_rule_planner.py -v`
Expected: 7 passed

**Step 5: Commit**

```bash
git add tests/test_rule_planner.py src/prv/planners/rule_based.py
git commit -m "feat: add rule-based planner baseline" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 9: Benchmark item format and constrained-fare generator

Each item starts from a real flight, builds constraints it satisfies, and in about 20% of items breaks one constraint so nothing can satisfy it. Six phrasing templates in three styles; `gds_b` glues the city pair (`DELDXB`) like real GDS input, which regex parsing cannot handle by design. Gold answers come from the oracle. `split_by_route` holds whole routes out of training.

**Files:**
- Create: `src/prv/bench/items.py`
- Create: `src/prv/bench/fare.py`
- Test: `tests/test_fare_bench.py`

**Step 1: Write the failing test**

`tests/test_fare_bench.py`

```python
from collections import Counter

from prv.bench.fare import TEMPLATES, sample_fare_items
from prv.bench.items import read_jsonl, split_by_route, write_jsonl
from prv.planners.rule_based import PlanningError, RuleBasedPlanner
from prv.schema import SearchPlan
from prv.tools.fare_search import search_for_plan
from prv.verify.constraints import best_option, valid_options
from prv.world.store import served_airports, world_as_of


def test_gold_answers_match_the_oracle(world):
    for item in sample_fare_items(world, n=60, seed=1):
        plan = SearchPlan.model_validate(item.plan)
        candidates = search_for_plan(world, plan)
        assert item.gold_valid_ids == [o.segment_id for o in valid_options(plan, candidates)]
        best = best_option(plan, candidates)
        assert item.gold_best_id == (best.segment_id if best else None)
        assert item.satisfiable == bool(item.gold_valid_ids)


def test_unsatisfiable_share_is_close_to_requested(world):
    items = sample_fare_items(world, n=200, seed=2, unsat_share=0.25)
    share = sum(not item.satisfiable for item in items) / len(items)
    assert len(items) == 200
    assert 0.15 <= share <= 0.35


def test_generation_is_reproducible(world):
    assert sample_fare_items(world, n=20, seed=3) == sample_fare_items(world, n=20, seed=3)


def test_all_styles_and_templates_are_used(world):
    items = sample_fare_items(world, n=200, seed=4)
    assert set(Counter(item.style for item in items)) == set(TEMPLATES)
    assert {item.template for item in items} == {name for pairs in TEMPLATES.values() for name, _ in pairs}


def test_rule_planner_recovers_most_gds_a_and_loose_a_plans(world):
    planner = RuleBasedPlanner(served_airports(world), world_as_of(world))
    items = [i for i in sample_fare_items(world, n=200, seed=5) if i.template in {"gds_a", "loose_a"}]
    keys = ("origin", "dest", "date", "baggage_kg", "max_price_per_pax", "airline", "date_flex_days")
    correct = 0
    for item in items:
        try:
            parsed = planner.plan(item.query).model_dump(mode="json")
        except PlanningError:
            continue
        gold = item.plan
        if all(parsed[k] == gold[k] for k in keys) and parsed["pax"]["adt"] + parsed["pax"]["chd"] == (
                gold["pax"]["adt"] + gold["pax"]["chd"]):
            correct += 1
    assert correct / len(items) >= 0.9


def test_jsonl_round_trip_and_route_split(world, tmp_path):
    items = sample_fare_items(world, n=40, seed=6)
    write_jsonl(items, tmp_path / "fare.jsonl")
    assert read_jsonl(tmp_path / "fare.jsonl") == items
    train, test = split_by_route(items, test_share=0.3, seed=0)
    assert len(train) + len(test) == len(items)
    assert not ({i.route for i in train} & {i.route for i in test})
```

**Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_fare_bench.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prv.bench.fare'`

**Step 3: Write the minimal implementation**

`src/prv/bench/items.py`

```python
"""Benchmark item format shared by every problem type, plus JSONL helpers and the route split."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BenchItem:
    item_id: str
    problem_type: str           # fare | policy | personalised | composite
    style: str                  # gds | loose | plain
    template: str               # e.g. "gds_a"; lets the test split hold out whole templates
    query: str
    plan: dict                  # the true SearchPlan, as JSON-ready dict
    satisfiable: bool
    gold_valid_ids: list[int] = field(default_factory=list)
    gold_best_id: int | None = None

    @property
    def route(self) -> str:
        return f"{self.plan.get('origin')}-{self.plan.get('dest')}"


def write_jsonl(items: list[BenchItem], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(asdict(item), ensure_ascii=False) + "\n" for item in items)


def read_jsonl(path: Path | str) -> list[BenchItem]:
    with open(path, encoding="utf-8") as handle:
        return [BenchItem(**json.loads(line)) for line in handle if line.strip()]


def split_by_route(items: list[BenchItem], test_share: float = 0.3,
                   seed: int = 0) -> tuple[list[BenchItem], list[BenchItem]]:
    """(train_dev, test) with whole routes held out of training, so a model can't memorise routes."""
    routes = sorted({item.route for item in items})
    random.Random(seed).shuffle(routes)
    test_routes = set(routes[: max(1, round(len(routes) * test_share))])
    train = [item for item in items if item.route not in test_routes]
    test = [item for item in items if item.route in test_routes]
    return train, test
```

`src/prv/bench/fare.py`

```python
"""Constrained-fare benchmark generator.

Each item starts from a real flight in the world, builds constraints that flight satisfies, and
optionally breaks one constraint so no flight can satisfy it. The gold answer is computed by the
oracle: the same fare search + hard-constraint verifier, run on the TRUE plan.

    uv run python -m prv.bench.fare --world data/world.db --n 400 --out data/bench/fare.jsonl
"""

from __future__ import annotations

import argparse
import math
import random
import sqlite3
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

from prv.bench.items import BenchItem, write_jsonl
from prv.normalize.dates import MONTHS, to_gds
from prv.schema import FlightOption, Pax, PlanType, SearchPlan
from prv.tools.fare_search import all_flights, search_for_plan
from prv.verify.constraints import best_option, valid_options
from prv.world.store import airport_city, open_world, world_as_of

BAGGAGE_STEPS = (15, 20, 25, 30, 35)
UNSAT_KINDS = ("baggage", "price", "seats", "airline")

Renderer = Callable[[SearchPlan, str, str], str]


def _k(amount: int) -> str:
    return f"{amount / 1000:g}k"


def _gds_a(p: SearchPlan, _co: str, _cd: str) -> str:
    parts = [f"{p.origin}-{p.dest}", to_gds(p.date), f"{p.pax.adt}ADT"]
    if p.pax.chd:
        parts.append(f"{p.pax.chd}CHD")
    if p.date_flex_days:
        parts.append(f"+/-{p.date_flex_days}D")
    if p.baggage_kg:
        parts.append(f"{p.baggage_kg}KG")
    if p.max_price_per_pax:
        parts.append(f"MAX {_k(p.max_price_per_pax).upper()}")
    if p.airline:
        parts.append(f"{p.airline} ONLY")
    parts.append("CHEAPEST")
    return " ".join(parts)


def _gds_b(p: SearchPlan, _co: str, _cd: str) -> str:
    # Real GDS habit: city pair glued together (DELDXB). Harder for regex parsers on purpose.
    parts = [to_gds(p.date), f"{p.origin}{p.dest}", f"{p.pax.adt}ADT"]
    if p.pax.chd:
        parts.append(f"{p.pax.chd}CHD")
    parts.append("LOWEST")
    if p.baggage_kg:
        parts.append(f"BAG {p.baggage_kg}K")
    if p.max_price_per_pax:
        parts.append(f"BUDGET {p.max_price_per_pax}")
    if p.airline:
        parts.append(f"/{p.airline}")
    if p.date_flex_days:
        parts.append(f"FLEX{p.date_flex_days}")
    return " ".join(parts)


def _loose_a(p: SearchPlan, _co: str, _cd: str) -> str:
    parts = [p.origin.lower(), p.dest.lower(), f"{p.date.day} {MONTHS[p.date.month - 1].lower()}",
             f"{p.pax.seats} pax"]
    if p.baggage_kg:
        parts.append(f"{p.baggage_kg}kg")
    if p.max_price_per_pax:
        parts.append(f"under {_k(p.max_price_per_pax)}")
    if p.airline:
        parts.append(f"{p.airline.lower()} only")
    if p.date_flex_days:
        parts.append(f"flexible {p.date_flex_days}")
    parts.append("cheapest")
    return " ".join(parts)


def _loose_b(p: SearchPlan, _co: str, _cd: str) -> str:
    text = f"need {p.pax.seats} seats {p.origin.lower()} to {p.dest.lower()} on {p.date.day}/{p.date.month}"
    if p.baggage_kg:
        text += f" with {p.baggage_kg} kg bag"
    if p.max_price_per_pax:
        text += f" budget {p.max_price_per_pax}"
    if p.airline:
        text += f" {p.airline} only"
    if p.date_flex_days:
        text += f" +-{p.date_flex_days} days ok"
    return text + " lowest pls"


def _plain_a(p: SearchPlan, co: str, cd: str) -> str:
    who = f"{p.pax.adt} adults" + (f" and {p.pax.chd} children" if p.pax.chd else "")
    text = f"Find the cheapest flight from {co} to {cd} on {p.date.day} {p.date:%B} for {who}"
    if p.baggage_kg:
        text += f" with at least {p.baggage_kg} kg baggage"
    if p.max_price_per_pax:
        text += f" under ₹{p.max_price_per_pax} per person"
    if p.airline:
        text += f" on {p.airline}"
    if p.date_flex_days:
        text += f"; the date can move by {p.date_flex_days} days"
    return text + "."


def _plain_b(p: SearchPlan, co: str, cd: str) -> str:
    text = f"Please suggest the lowest fare {co} to {cd} around {p.date.day} {p.date:%B} for {p.pax.seats} people"
    if p.baggage_kg:
        text += f", {p.baggage_kg} kg check-in needed"
    if p.max_price_per_pax:
        text += f", budget ₹{p.max_price_per_pax} each"
    if p.airline:
        text += f", only {p.airline}"
    if p.date_flex_days:
        text += f", ±{p.date_flex_days} days is fine"
    return text + "."


TEMPLATES: dict[str, list[tuple[str, Renderer]]] = {
    "gds": [("gds_a", _gds_a), ("gds_b", _gds_b)],
    "loose": [("loose_a", _loose_a), ("loose_b", _loose_b)],
    "plain": [("plain_a", _plain_a), ("plain_b", _plain_b)],
}


def _plan_around(target: FlightOption, as_of, rng: random.Random) -> SearchPlan:
    """Constraints the target flight satisfies."""
    flex = rng.choice((0, 0, 0, 1, 2))
    shift = rng.randint(-flex, flex) if flex else 0
    day = max(target.flight_date + timedelta(days=shift), as_of + timedelta(days=1))
    seats = min(target.seats_left, 6)
    adt = rng.randint(1, seats)
    chd = 1 if adt < seats and rng.random() < 0.2 else 0
    baggage = rng.choice([b for b in BAGGAGE_STEPS if b <= target.baggage_kg]) if rng.random() < 0.5 else None
    budget = (math.ceil(target.fare_per_pax * rng.uniform(1.0, 1.25) / 500) * 500
              if rng.random() < 0.5 else None)
    return SearchPlan(
        type=PlanType.FARE, origin=target.origin, dest=target.dest, date=day, date_flex_days=flex,
        pax=Pax(adt=adt, chd=chd), baggage_kg=baggage, max_price_per_pax=budget,
        airline=target.airline if rng.random() < 0.2 else None,
    )


def _break_one(plan: SearchPlan, window: list[FlightOption], airlines: list[str],
               rng: random.Random) -> SearchPlan | None:
    """Tighten one constraint beyond what any flight in the window offers."""
    kinds = list(UNSAT_KINDS)
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "baggage":
            return plan.model_copy(update={"baggage_kg": max(o.baggage_kg for o in window) + 5})
        if kind == "price":
            cap = (min(o.fare_per_pax for o in window) * 7 // 10) // 500 * 500
            if cap >= 500:
                return plan.model_copy(update={"max_price_per_pax": cap})
        if kind == "seats":
            need = max(o.seats_left for o in window) + 1
            if need <= 9:
                return plan.model_copy(update={"pax": Pax(adt=need)})
        if kind == "airline":
            absent = sorted(set(airlines) - {o.airline for o in window})
            if absent:
                return plan.model_copy(update={"airline": rng.choice(absent)})
    return None


def sample_fare_items(conn: sqlite3.Connection, n: int, seed: int = 13, unsat_share: float = 0.2,
                      styles: tuple[str, ...] = ("gds", "loose", "plain")) -> list[BenchItem]:
    rng = random.Random(seed)
    as_of = world_as_of(conn)
    flights = all_flights(conn)
    with_seats = [f for f in flights if f.seats_left > 0]
    airlines = sorted({f.airline for f in flights})
    items: list[BenchItem] = []
    attempts = 0
    while len(items) < n and attempts < n * 50:
        attempts += 1
        target = rng.choice(with_seats)
        plan = _plan_around(target, as_of, rng)
        want_unsat = rng.random() < unsat_share
        if want_unsat:
            window = search_for_plan(conn, plan)
            plan = _break_one(plan, window, airlines, rng)
            if plan is None:
                continue
        candidates = search_for_plan(conn, plan)
        valid = valid_options(plan, candidates)
        if bool(valid) == want_unsat:
            continue
        best = best_option(plan, candidates)
        style = rng.choice(styles)
        template, render = rng.choice(TEMPLATES[style])
        query = render(plan, airport_city(conn, plan.origin), airport_city(conn, plan.dest))
        items.append(BenchItem(
            item_id=f"fare-{seed}-{len(items):05d}", problem_type="fare", style=style, template=template,
            query=query, plan=plan.model_dump(mode="json"), satisfiable=not want_unsat,
            gold_valid_ids=[o.segment_id for o in valid], gold_best_id=best.segment_id if best else None,
        ))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate constrained-fare benchmark items")
    parser.add_argument("--world", type=Path, default=Path("data/world.db"))
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--unsat-share", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("data/bench/fare.jsonl"))
    args = parser.parse_args()
    conn = open_world(args.world)
    items = sample_fare_items(conn, args.n, args.seed, args.unsat_share)
    write_jsonl(items, args.out)
    print(f"wrote {len(items)} items to {args.out}")


if __name__ == "__main__":
    main()
```

**Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_fare_bench.py -v`
Expected: 6 passed

**Step 5: Commit**

```bash
git add tests/test_fare_bench.py src/prv/bench/items.py src/prv/bench/fare.py
git commit -m "feat: generate constrained-fare benchmark" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 10: Build the real world and the first benchmark file

No new code: run the CLIs against the real recommender database and check the output looks sane.

**Step 1: Point at the recommender database**

The URL is the same `DATABASE_URL` as in `E:\ATS\gt-ml-agency-recommender\backend\.env`. Set it in the shell only; do not write it to any file in this project.

```powershell
$env:RECOMMENDER_DATABASE_URL = "<paste the recommender DATABASE_URL here>"
```

**Step 2: Build the world**

Run: `uv run python -m prv.world.build --source-url $env:RECOMMENDER_DATABASE_URL --out data/world.db`
Expected: a dict like `{'airports': ..., 'agencies': 360, 'flights': ~1000-1100}` (live departures after the as-of date).

**Step 3: Generate the fare benchmark**

Run: `uv run python -m prv.bench.fare --world data/world.db --n 400 --out data/bench/fare.jsonl`
Expected: `wrote 400 items to data/bench/fare.jsonl`

**Step 4: Sanity checks**

Run:
```bash
uv run python -c "from prv.bench.items import read_jsonl; from collections import Counter; i=read_jsonl('data/bench/fare.jsonl'); print(len(i), Counter(x.style for x in i), sum(not x.satisfiable for x in i)/len(i))"
```
Expected: 400 items, all three styles present, unsatisfiable share about 0.2.

**Step 5: Run the whole suite and lint**

Run: `uv run pytest -q` then `uv run ruff check .`
Expected: 68 passed; `All checks passed!`

**Step 6: Commit the benchmark (not the world file, which is git-ignored)**

```bash
git add data/bench/fare.jsonl
git commit -m "data: add first constrained-fare benchmark (400 items)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Later phases (each gets its own plan when the previous phase is done)

| Phase | Weeks | Scope | Design section |
|---|---|---|---|
| 2 | 2–4 | Document corpus (46 real flyers + generated fare rules and policies), hybrid BM25 + bge-small retrieval with reciprocal rank fusion, NLI grounding check, policy benchmark items | 4.3, 4.4, 5.1 |
| 3 | 5–6 | LangGraph pipeline: coordinator, relaxation-ladder reflector, abstention, answer composer with citations; recommender wrapped as the personalised tool; composite and personalised benchmark items | 3, 4.2, 4.5, 4.6 |
| 4 | 6 | Baselines S0 plain RAG, S1 ReAct agent, S2 CrewAI coordinator–worker–delegator | 7.1 |
| 5 | 7–8 | Planner fine-tuning notebooks for Colab (Qwen2.5 1.5B LoRA, 3B QLoRA), GGUF export, Ollama planner adapter | 6 |
| 6 | 9–12 | Evaluation harness, metrics, bootstrap CIs and McNemar tests, ablations, human-written query set, error analysis | 7.2 |
