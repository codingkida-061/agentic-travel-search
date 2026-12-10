"""Load the search manifest and the replayed offer records into one SQLite file for the thesis.

Inputs are contract 1 (``manifest.jsonl``, one row per logged search) and contract 2
(``offers.jsonl``, one row per normalised offer, written by the replay driver). Output tables:

* ``searches`` -- the manifest columns. Lists are JSON text, booleans 0/1. ``search_id`` is the
  key; a repeated id keeps its first row and is counted in ``searches_duplicate``. There is no
  ``trace_dir`` column: trace folder names hold raw organisation/user ids, so only the
  ``has_trace`` flag is stored (an older manifest's ``trace_dir`` is reduced to that flag).
* ``offers``   -- the contract-2 columns (lists and ``segments`` as JSON text) plus
  ``departure_date`` (the local date of ``departure``, for the route/date index),
  ``baggage_kg`` / ``cabin_baggage_kg`` (``prv.logs.baggage.parse_baggage_kg`` of the texts),
  ``refundable`` (``'yes'|'no'|'partial'|'unknown'`` from ``refundable_text``) and
  ``price_adt_source``: ``'record'`` when the supplier priced the adult, ``'derived'`` when it was
  ``price_total / adult`` for an adults-only party, NULL when neither was possible.
* ``segments`` -- one row per segment, ``offer_rowid`` referencing ``offers``.
* ``meta``     -- schema version, build time, input paths and the summary counts.

Offers whose ``search_id`` is not in the manifest are kept and counted (``offers_without_search``).
Unreadable lines are skipped and counted. The database is built in a temp file and swapped in.

    uv run python -m prv.logs.offer_store --manifest data/interim/manifest.jsonl \\
        --offers data/interim/offers.jsonl --out data/interim/offers.db
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prv.logs.baggage import parse_baggage_kg

SCHEMA_VERSION = 2
REFUNDABLE_VALUES = ("yes", "no", "partial", "unknown")
_BATCH = 5_000

DDL = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE searches (
    search_id         TEXT PRIMARY KEY,
    has_trace         INTEGER NOT NULL,
    ts                TEXT,
    agency            TEXT,
    user              TEXT,
    trip_type         TEXT,
    origin            TEXT,
    destination       TEXT,
    departure_date    TEXT,
    return_date       TEXT,
    adult             INTEGER,
    children          INTEGER,
    infants           INTEGER,
    cabin_class       TEXT,
    clean             INTEGER NOT NULL,
    drop_reasons      TEXT NOT NULL,
    organic           INTEGER NOT NULL,
    suppliers_present TEXT NOT NULL
);
CREATE TABLE offers (
    offer_rowid          INTEGER PRIMARY KEY,
    search_id            TEXT NOT NULL REFERENCES searches (search_id),
    supplier             TEXT NOT NULL,
    response_file        TEXT,
    offer_index          INTEGER,
    observed_at          TEXT,
    airline              TEXT,
    flight_numbers       TEXT NOT NULL,
    origin               TEXT,
    destination          TEXT,
    departure            TEXT,
    departure_date       TEXT,
    arrival              TEXT,
    stops                INTEGER,
    duration_min         INTEGER,
    cabin                TEXT,
    fare_family          TEXT,
    fare_basis           TEXT,
    price_total          REAL,
    currency             TEXT,
    price_adt            REAL,
    price_adt_source     TEXT CHECK (price_adt_source IN ('record', 'derived')),
    checked_baggage_text TEXT,
    cabin_baggage_text   TEXT,
    baggage_kg           INTEGER,
    cabin_baggage_kg     INTEGER,
    refundable_text      TEXT,
    refundable           TEXT NOT NULL CHECK (refundable IN ('yes', 'no', 'partial', 'unknown')),
    seats_available      INTEGER,
    bound                INTEGER,
    segments             TEXT NOT NULL,
    raw_keys             TEXT NOT NULL
);
CREATE TABLE segments (
    segment_rowid INTEGER PRIMARY KEY,
    offer_rowid   INTEGER NOT NULL REFERENCES offers (offer_rowid),
    seg_index     INTEGER NOT NULL,
    flight_number TEXT,
    airline       TEXT,
    origin        TEXT,
    destination   TEXT,
    departure     TEXT,
    arrival       TEXT
);
"""

# Built after the bulk load, which is faster than maintaining them row by row.
INDEXES = """
CREATE INDEX idx_offers_route_date   ON offers (origin, destination, departure_date);
CREATE INDEX idx_offers_search       ON offers (search_id);
CREATE INDEX idx_offers_supplier     ON offers (supplier);
CREATE INDEX idx_searches_route_date ON searches (origin, destination, departure_date);
CREATE INDEX idx_segments_offer      ON segments (offer_rowid);
"""

SEARCH_COLUMNS = (
    "search_id", "has_trace", "ts", "agency", "user", "trip_type", "origin", "destination",
    "departure_date", "return_date", "adult", "children", "infants", "cabin_class", "clean",
    "drop_reasons", "organic", "suppliers_present",
)
OFFER_COLUMNS = (
    "offer_rowid", "search_id", "supplier", "response_file", "offer_index", "observed_at", "airline",
    "flight_numbers", "origin", "destination", "departure", "departure_date", "arrival", "stops",
    "duration_min", "cabin", "fare_family", "fare_basis", "price_total", "currency", "price_adt",
    "price_adt_source", "checked_baggage_text", "cabin_baggage_text", "baggage_kg", "cabin_baggage_kg",
    "refundable_text", "refundable", "seats_available", "bound", "segments", "raw_keys",
)
SEGMENT_COLUMNS = (
    "offer_rowid", "seg_index", "flight_number", "airline", "origin", "destination", "departure", "arrival",
)


# ── refundability ──────────────────────────────────────────────────────────────────────────────────

_PARTIAL = re.compile(
    r"PARTIAL|\bREFUNDABLE\s+(?:WITH|SUBJECT\s+TO|AFTER)\b[^.;]*?(?:PENALT|CHARGE|FEE|DEDUCT)"
)
_NOT_REFUNDABLE = re.compile(
    r"\bNON[\s_-]*REF(?:UNDABLE)?\b|\bNOT\s+REFUNDABLE\b|\bNO\s+REFUNDS?\b|\bNRF\b"
    r"|\bREFUNDS?\s+(?:IS\s+|ARE\s+)?NOT\s+(?:PERMITTED|ALLOWED|POSSIBLE)\b"
)
_REFUNDABLE = re.compile(r"\bREFUNDABLE\b")
_TRUE_TOKENS = frozenset({"TRUE", "YES", "Y"})
_FALSE_TOKENS = frozenset({"FALSE", "NO", "N"})


def parse_refundable(value: Any) -> str:
    """``refundable_text`` (or the raw value) -> ``'yes'|'no'|'partial'|'unknown'``.

    Reads what the portal's ``normalize_refundable`` reads -- booleans, ``refundable`` /
    ``partially_refundable`` / ``non_refundable`` (also as ``FareStatus.X`` from a ``str()`` of the
    enum) -- plus the prose spellings suppliers file ("Non Refundable", "Partially Refundable",
    "Refundable with penalty"). Partial wins over no, no over yes, so "Non-refundable (taxes
    refundable)" is ``'no'``. A number is never a claim (the same key carries a cancellation amount
    on some responses), so it is ``'unknown'``, as is anything unrecognised.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, str):
        return "unknown"
    token = " ".join(value.upper().split()).removeprefix("FARESTATUS.")
    if not token:
        return "unknown"
    if token in _TRUE_TOKENS:
        return "yes"
    if token in _FALSE_TOKENS:
        return "no"
    if _PARTIAL.search(token):
        return "partial"
    if _NOT_REFUNDABLE.search(token):
        return "no"
    if _REFUNDABLE.search(token):
        return "yes"
    return "unknown"


# ── value coercion (records come from another process; never trust their types) ──────────────────

def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    text = str(value)
    return text if text.strip() else None


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        return int(value)
    return None


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.replace(",", ""))
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _flag(value: Any) -> int:
    if isinstance(value, str):
        return int(value.strip().lower() in {"true", "1", "yes", "y"})
    return int(bool(value)) if isinstance(value, (bool, int)) else 0


def _json_list(value: Any) -> str:
    if value is None:
        items: list = []
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    return json.dumps(items, ensure_ascii=False)


def _local_date(value: Any) -> str | None:
    """The calendar date as written ("2026-09-20T22:00:00+05:30" -> "2026-09-20"), never shifted."""
    if isinstance(value, str) and re.match(r"\d{4}-\d{2}-\d{2}", value):
        return value[:10]
    return None


def _read_jsonl(path: Path) -> Iterator[dict | None]:
    """Each non-blank line as a dict, or None for a line that is not a JSON object."""
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                yield None
                continue
            yield record if isinstance(record, dict) else None


def _key(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


# ── rows ───────────────────────────────────────────────────────────────────────────────────────────

def _has_trace(record: dict) -> int:
    """The manifest's has_trace flag; an older manifest's trace_dir path counts only as present/absent."""
    if "has_trace" in record:
        return _flag(record.get("has_trace"))
    return 1 if _text(record.get("trace_dir")) else 0


def _search_row(record: dict) -> tuple:
    return (
        record["search_id"], _has_trace(record), _text(record.get("ts")),
        _text(record.get("agency")), _text(record.get("user")), _text(record.get("trip_type")),
        _text(record.get("origin")), _text(record.get("destination")), _text(record.get("departure_date")),
        _text(record.get("return_date")), _int(record.get("adult")), _int(record.get("children")),
        _int(record.get("infants")), _text(record.get("cabin_class")), _flag(record.get("clean")),
        _json_list(record.get("drop_reasons")), _flag(record.get("organic")),
        _json_list(record.get("suppliers_present")),
    )


def _price_adt(record: dict, price_total: float | None, party: tuple | None) -> tuple[float | None, str | None]:
    filed = _float(record.get("price_adt"))
    if filed is not None:
        return filed, "record"
    if price_total is None or party is None:
        return None, None
    adult, children, infants = party
    if adult and adult > 0 and not children and not infants:
        return round(price_total / adult, 2), "derived"
    return None, None


def _offer_row(rowid: int, record: dict, party: tuple | None) -> tuple:
    price_total = _float(record.get("price_total"))
    price_adt, price_adt_source = _price_adt(record, price_total, party)
    checked_text = _text(record.get("checked_baggage_text"))
    cabin_text = _text(record.get("cabin_baggage_text"))
    refundable_raw = record.get("refundable_text")
    segments = record.get("segments")
    values = {
        "offer_rowid": rowid,
        "search_id": record["search_id"],
        "supplier": record["supplier"],
        "response_file": _text(record.get("response_file")),
        "offer_index": _int(record.get("offer_index")),
        "observed_at": _text(record.get("observed_at")),
        "airline": _text(record.get("airline")),
        "flight_numbers": _json_list(record.get("flight_numbers")),
        "origin": _text(record.get("origin")),
        "destination": _text(record.get("destination")),
        "departure": _text(record.get("departure")),
        "departure_date": _local_date(record.get("departure")),
        "arrival": _text(record.get("arrival")),
        "stops": _int(record.get("stops")),
        "duration_min": _int(record.get("duration_min")),
        "cabin": _text(record.get("cabin")),
        "fare_family": _text(record.get("fare_family")),
        "fare_basis": _text(record.get("fare_basis")),
        "price_total": price_total,
        "currency": _text(record.get("currency")),
        "price_adt": price_adt,
        "price_adt_source": price_adt_source,
        "checked_baggage_text": checked_text,
        "cabin_baggage_text": cabin_text,
        "baggage_kg": parse_baggage_kg(checked_text),
        "cabin_baggage_kg": parse_baggage_kg(cabin_text),
        "refundable_text": _text(refundable_raw),
        "refundable": parse_refundable(refundable_raw),
        "seats_available": _int(record.get("seats_available")),
        "bound": _int(record.get("bound")),
        "segments": json.dumps(segments if isinstance(segments, list) else [], ensure_ascii=False),
        "raw_keys": _json_list(record.get("raw_keys")),
    }
    return tuple(values[column] for column in OFFER_COLUMNS)


def _segment_rows(rowid: int, segments: Any) -> list[tuple]:
    if not isinstance(segments, list):
        return []
    return [
        (rowid, index, _text(seg.get("flight_number")), _text(seg.get("airline")), _text(seg.get("origin")),
         _text(seg.get("destination")), _text(seg.get("departure")), _text(seg.get("arrival")))
        for index, seg in enumerate(segments)
        if isinstance(seg, dict)
    ]


def _insert(conn: sqlite3.Connection, table: str, columns: tuple[str, ...], rows: list[tuple]) -> None:
    if rows:
        placeholders = ", ".join("?" * len(columns))
        conn.executemany(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})", rows)


# ── build ──────────────────────────────────────────────────────────────────────────────────────────

def _load(conn: sqlite3.Connection, manifest_path: Path, offers_path: Path) -> dict:
    parties: dict[str, tuple] = {}
    search_rows: list[tuple] = []
    duplicate = bad_searches = clean = 0
    for record in _read_jsonl(manifest_path):
        search_id = _key(record.get("search_id")) if record else None
        if search_id is None:
            bad_searches += 1
            continue
        if search_id in parties:
            duplicate += 1
            continue
        row = _search_row(record)
        parties[search_id] = (row[10], row[11], row[12])  # adult, children, infants
        clean += row[14]
        search_rows.append(row)
    _insert(conn, "searches", SEARCH_COLUMNS, search_rows)

    per_supplier: Counter = Counter()
    refundable = Counter(dict.fromkeys(REFUNDABLE_VALUES, 0))
    offers = bad_offers = orphans = segments = baggage_known = derived = 0
    offer_batch: list[tuple] = []
    segment_batch: list[tuple] = []
    for record in _read_jsonl(offers_path):
        if record is None or _key(record.get("search_id")) is None or _key(record.get("supplier")) is None:
            bad_offers += 1
            continue
        offers += 1
        party = parties.get(record["search_id"])
        orphans += party is None
        row = _offer_row(offers, record, party)
        values = dict(zip(OFFER_COLUMNS, row, strict=True))
        per_supplier[values["supplier"]] += 1
        refundable[values["refundable"]] += 1
        baggage_known += values["baggage_kg"] is not None
        derived += values["price_adt_source"] == "derived"
        offer_batch.append(row)
        seg_rows = _segment_rows(offers, record.get("segments"))
        segments += len(seg_rows)
        segment_batch.extend(seg_rows)
        if len(offer_batch) >= _BATCH:
            _insert(conn, "offers", OFFER_COLUMNS, offer_batch)
            _insert(conn, "segments", SEGMENT_COLUMNS, segment_batch)
            offer_batch, segment_batch = [], []
    _insert(conn, "offers", OFFER_COLUMNS, offer_batch)
    _insert(conn, "segments", SEGMENT_COLUMNS, segment_batch)

    return {
        "searches": len(search_rows),
        "searches_clean": clean,
        "searches_duplicate": duplicate,
        "searches_bad_lines": bad_searches,
        "offers": offers,
        "offers_bad_lines": bad_offers,
        "offers_without_search": orphans,
        "segments": segments,
        "offers_per_supplier": dict(sorted(per_supplier.items())),
        "refundable": {value: refundable[value] for value in REFUNDABLE_VALUES},
        "baggage_kg_known": baggage_known,
        "price_adt_derived": derived,
    }


def build_offer_store(manifest_path: Path | str, offers_path: Path | str, out_db: Path | str) -> dict:
    """Build ``out_db`` from the manifest and offer records, replacing any previous file. Returns counts."""
    started = time.perf_counter()
    manifest_path, offers_path, out_db = Path(manifest_path), Path(offers_path), Path(out_db)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_db.with_name(out_db.name + ".tmp")
    tmp.unlink(missing_ok=True)

    conn = sqlite3.connect(tmp)
    try:
        conn.execute("PRAGMA journal_mode = OFF")  # a throwaway file until the swap below
        conn.execute("PRAGMA synchronous = OFF")
        conn.executescript(DDL)
        summary = _load(conn, manifest_path, offers_path)
        conn.executescript(INDEXES)
        conn.execute("ANALYZE")
        meta = {
            "schema_version": str(SCHEMA_VERSION),
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "manifest_path": str(manifest_path.resolve()),
            "offers_path": str(offers_path.resolve()),
            **{k: json.dumps(v) if isinstance(v, dict) else str(v) for k, v in summary.items()},
        }
        conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta.items())
        conn.commit()
    except BaseException:
        conn.close()
        tmp.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp, out_db)

    summary["out_db"] = str(out_db)
    summary["seconds"] = round(time.perf_counter() - started, 3)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("data/interim/manifest.jsonl"))
    parser.add_argument("--offers", type=Path, default=Path("data/interim/offers.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/interim/offers.db"))
    args = parser.parse_args(argv)
    print(json.dumps(build_offer_store(args.manifest, args.offers, args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
