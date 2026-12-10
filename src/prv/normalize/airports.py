"""City names, old names and typos to IATA airport codes.

Ported from the Flyer Service (E:/pythonProject/Flyer-services/app/utils/airports.py) so that
Project 1's resolver is the one the thesis pipeline uses. The reference files in data/reference
are copied from that project.

Lessons from testing:
- Almost every common three-letter word (THE, FOR, PAX, MAX, NOV...) is a real airport code
  somewhere in the world. Callers that scan free text must pass `allowed`, the airports actually
  served, or ordinary words become airports.
- The fuzzy threshold stays at 90 (as in the Flyer Service): a wrong airport is worse than none.
  Letter swaps such as "Dehli" score 80 and are deliberately rejected.
- The airport list names some served cities differently (Calicut, Medina) or collides with them
  ("Bali" is also a town in Cameroon, "GOA" is Genoa's code). Curated names for the airports this
  thesis serves live in served_city_names.json and are checked before codes.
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
        self.code_to_city: dict[str, str] = {}
        with open(reference_dir / "airports.csv", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = (row.get("iata_code") or "").strip().upper()
                city = (row.get("city") or "").strip().lower()
                if len(code) != 3:
                    continue
                self.codes.add(code)
                self.name_to_code.setdefault(city, code)
                if city:
                    self.code_to_city.setdefault(code, city)
        self.aliases = self._load_json(reference_dir / "city_aliases.json")
        # Curated names win over the CSV (e.g. "delhi" is only "new delhi" in the CSV) and over codes.
        self.curated: dict[str, str] = {}
        for filename in ("preferred_airports.json", "served_city_names.json"):
            curated = self._load_json(reference_dir / filename)
            self.curated.update({name.lower(): code.upper() for name, code in curated.items()})
        self.name_to_code.update(self.curated)
        self.names = list(self.name_to_code)
        # Display names: the first curated name per code that is not an old name ("bombay" -> "mumbai").
        curated_names: dict[str, str] = {}
        for name, code in self.curated.items():
            if name not in self.aliases:
                curated_names.setdefault(code, name)
        self.code_to_city.update(curated_names)

    @staticmethod
    def _load_json(path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def is_code(self, value: str) -> bool:
        return value.strip().upper() in self.codes

    def city_of(self, code: str) -> str | None:
        """Lower-case city name for an airport code, or None. Curated names win over the CSV."""
        return self.code_to_city.get(code.strip().upper())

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
        name = self.aliases.get(value.lower(), value.lower())
        if name in self.curated:
            return self.curated[name]
        if len(value) == 3 and value.upper() in self.codes:
            return value.upper()
        if name in self.name_to_code:
            return self.name_to_code[name]
        match = process.extractOne(name, self.names, scorer=fuzz.WRatio)
        if match and match[1] >= MATCH_THRESHOLD:
            return self.name_to_code[match[0]]
        return None


@lru_cache(maxsize=1)
def default_resolver() -> AirportResolver:
    return AirportResolver()
