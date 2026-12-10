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
    """One bookable departure, as returned by a fare search tool.

    Real supplier offers leave some facts unstated; those stay None and never satisfy a constraint
    on them (see verify.constraints)."""

    segment_id: int
    airline: str
    flight_number: str
    supplier: str
    origin: str
    dest: str
    flight_date: Date
    seats_left: int | None       # None: the supplier did not state a seat count
    fare_per_pax: int
    baggage_kg: int | None       # checked allowance; None: unknown, or pieces with no stated weight
    refundable: bool | None
    fare_family: str | None
    dep_time: str | None = None  # local departure time, "HH:MM"; None when the source has none
    priced_for_seats: int | None = None  # real offers: the party size the supplier priced the offer for
    # Where the price came from, for the B2B Portal assistant: the portal's search cache or the recorded
    # supplier responses (None for the simulated world and plain recorded demo data).
    source: Literal["portal_cache", "recorded", "live"] | None = None
    observed_at: str | None = None  # ISO time the price was captured
    base_fare_per_pax: int | None = None  # the agent's buy price; fare_per_pax is the agency's selling price
    cabin: str | None = None  # upper case ("ECONOMY", "BUSINESS"); None: not stated

    @property
    def evidence_id(self) -> str:
        return f"flight:{self.segment_id}"


class ConstraintCheck(BaseModel):
    """Result of checking one constraint of a plan against one piece of evidence."""

    name: str
    passed: bool
    expected: str
    actual: str
