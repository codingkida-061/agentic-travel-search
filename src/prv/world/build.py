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
from contextlib import closing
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

    # closing(): `with sqlite3.connect()` alone commits but leaves the file open, which on Windows
    # blocks deleting or rebuilding world.db in the same process (WinError 32).
    with closing(sqlite3.connect(out_path)) as world, world:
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
