"""Baggage allowance texts on replayed offers -> kilograms per adult.

The portal's supplier mappers hand over the allowance as display text. The spellings below are
the ones they emit (see each supplier's mapper in gt-portal-backend):

    "15 KG", "15 Kg", "35 kgs", "25 KGM"    a plain weight (KGM = UN/ECE kg code)    -> 15, 15, 35, 25
    "2 PC", "1 Pc", "2 piece(s)", "1 piece" a piece count with no weight            -> None
    "1 x 21 KG", "2 x 23 KG" (OMS)          bags x per-bag weight                   -> 21, 46
    "23 KG X 2 PC", "30 KG x 2" (AirIQ)     per-bag weight x bags                   -> 46, 60
    "2 PC 23 KG each", "2 pieces of 23 kg"  per-bag weight, count stated elsewhere  -> 46, 46
    "2 PC 30 KG" (AIX), "1 Pc, 20 KG"       pieces beside a weight, no multiplier   -> 30, 20
    "10kg (2 pieces)", "30 Kgs (2 Piece Only)"  the weight split over the pieces   -> 10, 30
    "20–30 KG (sector-dependent)" (SpiceJet) a range (hyphen, en/em dash, "to", "/") -> 20
    "25 KG / 30 KG / 20 KG" (Amadeus legs)  one allowance per leg, joined with "/"  -> 20
    "Not included" (Scoot), "Nil", "0 PC", "0", "Hand baggage only", "Chargeable"   -> 0

Semantics, decided once so every consumer reads the same number:

* The result is the **total free allowance in kilograms for one adult**, when the text
  determines it. It is an ``int`` (half-up rounding; pounds are converted at 0.45359237).
* **Pieces without a weight are unknown** (``None``): a piece concept does not say how heavy.
* **A multiplier multiplies.** ``N x W KG``, ``W KG x N`` and ``W KG each`` with a stated piece
  count mean N bags of W kg each, as ``mappers/values.py`` reads OMS's "2 x 23 KG".
* **Pieces beside a weight without a multiplier keep the weight.** AIX files its 30 kg
  international band as "2 PC 30 KG": the weight is the allowance and the pieces only cap how
  it may be split.
* **A range is its lower bound**, the allowance every sector in it is guaranteed.
* **A per-leg list is its smallest leg**, by the same reasoning. Amadeus's ``_join_leg_baggage``
  joins differing leg allowances with " / ", so a text whose "/"-separated parts *each* state a
  weight is read part by part and the minimum kept ("2 x 23 KG / 30 KG" -> 30). A slash with an
  unweighed side ("15 KG/PAX", "1PC/23KG", "20/30 KG") is not a list and reads as below.
  "25 KG / 1 PC" is ambiguous (two legs, or one 25 kg piece) and keeps the first-stated weight.
* **Explicit nothing is 0**: "Not included", "Nil", "None", "No (checked) baggage", "Hand/Cabin
  baggage only", "Chargeable" (no free allowance; the bag is sold), a zero weight or a zero
  piece count. A weight anywhere in the text wins over these words.
* When several unrelated weights appear, the **first stated** one is the allowance (the mappers
  lead with the adult's).
* A bare number is kilograms, as the AirIQ and CheapFixDeparture mappers read a unit-less value.
* Anything else ("Included", "As per airline policy", dimensions in cm) is ``None``.

CLI (parse texts, or audit how well the texts in an offers file parse)::

    uv run python -m prv.logs.baggage "30 KG x 2" "2 PC"
    uv run python -m prv.logs.baggage --offers data/interim/offers.jsonl --top 30
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

LB_TO_KG = 0.45359237
MAX_PIECES = 10  # a larger "count" in front of an x is a dimension or a typo, not a bag count

_NUM = r"(?<![\d.])\d+(?:\.\d+)?"
# KGM is the UN/ECE Rec. 20 code for kilograms, which AeroPrime files ("1 Pc, 25 KGM").
_UNIT = r"(?:KILOGRAMS?|KILOS?|KGMS?|KGS?|LBS?|POUNDS?)\b"
_PIECE_WORD = r"(?:PIECE\(S\)|(?:PIECES?|PCS?|PCE|BAGS?)\b)"
_TIMES = r"[X×*]"

# "2 x 23 KG", "2 pieces x 23kg", "2PC X 23KG", "2 pieces of 23 kg", "2 PC @ 23 KG"
_LEADING_MULTIPLIER = re.compile(
    rf"(?<![\d.])(?P<n>\d{{1,2}})\s*(?:{_PIECE_WORD}\s*)?{_TIMES}\s*(?P<w>{_NUM})\s*(?P<unit>{_UNIT})"
    rf"|(?<![\d.])(?P<n2>\d{{1,2}})\s*{_PIECE_WORD}\s*(?:OF|@)\s*(?:MAX(?:IMUM)?\.?\s*)?"
    rf"(?P<w2>{_NUM})\s*(?P<unit2>{_UNIT})"
)
# "30 KG x 2", "23 KG X 2 PC", "23KG*2" -- but not "7 KG x 55 x 40" or "... x 20 CM"
_TRAILING_MULTIPLIER = re.compile(
    rf"(?P<w>{_NUM})\s*(?P<unit>{_UNIT})\s*{_TIMES}\s*(?P<n>\d{{1,2}})(?![\d.])"
    rf"(?!\s*(?:{_TIMES}|CM\b|MM\b|IN\b|INCH))"
)
# "20-30 KG", "20–30 KG", "20 to 30 kg", "20KG-30KG", "20 KG / 30 KG"
_RANGE = re.compile(
    rf"(?P<lo>{_NUM})\s*(?P<lo_unit>{_UNIT})?\s*(?:-|TO\b|/)\s*(?P<hi>{_NUM})\s*(?P<unit>{_UNIT})"
)
_WEIGHT = re.compile(rf"(?P<w>{_NUM})\s*(?P<unit>{_UNIT})")
_PER_PIECE = re.compile(rf"\s*(?:EACH\b|PER\s*{_PIECE_WORD}|/\s*{_PIECE_WORD})")
_PIECES = re.compile(rf"(?<![\d.])(?P<n>\d{{1,2}})\s*{_PIECE_WORD}")
_BARE_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LEG_SEPARATOR = re.compile(r"\s*/\s*")
_NOTHING = re.compile(
    r"\bNOT\s+(?:INCLUDED|ALLOWED|OFFERED|PERMITTED)\b"
    r"|\bNIL\b|\bNONE\b|\bZERO\b|\bCHARGEABLE\b"
    r"|\bNO\s+(?:FREE\s+)?(?:CHECKED\s+|CHECK[\s-]?IN\s+|HOLD\s+)?(?:BAG(?:GAGE|S)?|LUGGAGE)\b"
    r"|\bNO\s+FREE\b"
    r"|\b(?:HAND|CABIN)\s+(?:BAG(?:GAGE)?|LUGGAGE)\s+ONLY\b"
    r"|\bWITHOUT\s+(?:CHECKED\s+)?(?:BAG(?:GAGE|S)?|LUGGAGE)\b"
)
_DASHES = str.maketrans({"–": "-", "—": "-", "‒": "-", "−": "-"})


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _kg(weight: str, unit: str | None) -> float:
    value = float(weight)
    return value * LB_TO_KG if unit and unit.upper().startswith(("LB", "POUND")) else value


def parse_baggage_kg(text: Any) -> int | None:
    """Total free baggage in kg for one adult, 0 for an explicit nothing, None when undeterminable.

    See the module docstring for the rules. Accepts the text the mappers emit; a bare int/float is
    read as kilograms and a bool (never an allowance) as unknown.
    """
    if text is None or isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return _round_half_up(text) if math.isfinite(text) and text >= 0 else None

    normalised = " ".join(str(text).translate(_DASHES).upper().split())
    if not normalised:
        return None
    if _BARE_NUMBER.fullmatch(normalised):
        return _round_half_up(float(normalised))

    legs = _LEG_SEPARATOR.split(normalised)
    if len(legs) > 1 and all(_WEIGHT.search(leg) for leg in legs):
        per_leg = [parse_baggage_kg(leg) for leg in legs]  # no "/" left in a leg: one level deep
        if all(kg is not None for kg in per_leg):
            return min(per_leg)

    if match := _LEADING_MULTIPLIER.search(normalised):
        count = int(match["n"] if match["n"] is not None else match["n2"])
        weight = match["w"] if match["w"] is not None else match["w2"]
        unit = match["unit"] if match["unit"] is not None else match["unit2"]
        if count <= MAX_PIECES:
            return _round_half_up(count * _kg(weight, unit))
    if (match := _TRAILING_MULTIPLIER.search(normalised)) and int(match["n"]) <= MAX_PIECES:
        return _round_half_up(int(match["n"]) * _kg(match["w"], match["unit"]))
    if match := _RANGE.search(normalised):
        low = _kg(match["lo"], match["lo_unit"] or match["unit"])
        high = _kg(match["hi"], match["unit"])
        return _round_half_up(min(low, high))
    if match := _WEIGHT.search(normalised):
        per_bag = _kg(match["w"], match["unit"])
        if _PER_PIECE.match(normalised, match.end()):
            pieces = next((int(p["n"]) for p in _PIECES.finditer(normalised) if int(p["n"]) > 0), 1)
            return _round_half_up(min(pieces, MAX_PIECES) * per_bag)
        return _round_half_up(per_bag)

    if any(int(p["n"]) == 0 for p in _PIECES.finditer(normalised)):
        return 0
    if _NOTHING.search(normalised):
        return 0
    return None


# ── CLI ────────────────────────────────────────────────────────────────────────────────────────────

_AUDITED_FIELDS = ("checked_baggage_text", "cabin_baggage_text")


def audit_offers(offers_path: Path | str, top: int = 20) -> dict:
    """How the baggage texts in an offers.jsonl parse: coverage, the commonest texts, the misses."""
    texts: dict[str, Counter] = {field: Counter() for field in _AUDITED_FIELDS}
    nulls: Counter = Counter()
    rows = bad = 0
    with open(offers_path, encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(record, dict):
                bad += 1
                continue
            rows += 1
            for field in _AUDITED_FIELDS:
                value = record.get(field)
                if value in (None, ""):
                    nulls[field] += 1
                else:
                    texts[field][str(value)] += 1

    report: dict[str, Any] = {"offers_file": str(offers_path), "bad_lines": bad}
    for field in _AUDITED_FIELDS:
        parsed = {text: parse_baggage_kg(text) for text in texts[field]}
        ranked = sorted(texts[field].items(), key=lambda item: (-item[1], item[0]))
        report[field] = {
            "offers": rows,
            "null_text": nulls[field],
            "parsed": sum(n for text, n in ranked if parsed[text] is not None),
            "unparsed": sum(n for text, n in ranked if parsed[text] is None),
            "distinct_texts": len(ranked),
            "top_texts": [[text, n, parsed[text]] for text, n in ranked[:top]],
            "top_unparsed": [[text, n] for text, n in ranked if parsed[text] is None][:top],
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("texts", nargs="*", help="baggage texts to parse")
    parser.add_argument("--offers", type=Path, help="audit the baggage texts of an offers.jsonl instead")
    parser.add_argument("--top", type=int, default=20, help="how many texts to list in an audit")
    args = parser.parse_args(argv)
    # ASCII-escaped JSON: a Windows pipe encodes stdout as cp1252, which cannot print every
    # character a supplier files ("₹"), and escapes still decode to the original text.
    if args.offers is not None:
        print(json.dumps(audit_offers(args.offers, args.top), indent=2))
    elif args.texts:
        print(json.dumps({text: parse_baggage_kg(text) for text in args.texts}))
    else:
        parser.error("give baggage texts or --offers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
