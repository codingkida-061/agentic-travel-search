"""Fare tools the pipeline can call. Both retrieve by route and date window only; the verifier decides."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Protocol

from prv.schema import FlightOption, SearchPlan
from prv.tools.fare_search import search_for_plan
from prv.tools.offer_search import search_offers_for_plan


class FareTool(Protocol):
    name: str

    def search(self, plan: SearchPlan) -> list[FlightOption]: ...


class WorldFareTool:
    """The simulated world (`data/world.db`)."""

    name = "world"

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def search(self, plan: SearchPlan) -> list[FlightOption]:
        return search_for_plan(self.conn, plan)


class OfferFareTool:
    """Replayed real offers of one snapshot: the searches a benchmark item's gold was computed from."""

    name = "offers"

    def __init__(self, conn: sqlite3.Connection, search_ids: Sequence[str]) -> None:
        self.conn = conn
        self.search_ids = list(search_ids)

    def search(self, plan: SearchPlan) -> list[FlightOption]:
        return search_offers_for_plan(self.conn, plan, self.search_ids)
