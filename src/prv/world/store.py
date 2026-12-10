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
