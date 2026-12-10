"""The B2B Portal assistant's view of flight prices. It never calls a supplier.

The assistant answers agents' fare questions in chat without running live searches, so it needs
two things only the portal can give it, both for the agency in the token:

* ``POST /assistant/cached-search`` -- the search fan-out in cache-only mode: each supplier answers
  from what agents' own searches already put in the cache, or not at all, and the offers come back
  priced exactly as the search page prices them (supply gate, markup, display contract).
* ``POST /assistant/price`` -- the agency's price for fares the assistant read elsewhere (its
  recorded supplier responses and its price estimates). Same enabled suppliers, same markup, same
  supply gate as a search, so the assistant never shows a net fare. ``oms`` (Fixed Departures) is
  always refused here: an old seat count or price for our own inventory is never safe to show.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import Identity, current_identity
from app.core.db import get_db_session
from app.domains.flight.schemas.flight_offer import FlightOffer
from app.domains.flight.schemas.flight_search import FlightSearchRequest
from app.domains.flight.services.flight_search_service import flight_search_service
from app.domains.flight.supply_rules import open_gate
from app.modules.configurations.services.supplier_config import organization_service

router = APIRouter()

#: Never priced from anything but a live search: our own inventory's seats and fares move.
_NEVER_PRICED = {"oms"}


class CacheInfo(BaseModel):
    state: str
    max_age_seconds: Optional[int] = None
    stale: int = 0


class CachedSearchResponse(BaseModel):
    offers: List[FlightOffer]
    cache: CacheInfo


class PriceItem(BaseModel):
    supplier: str
    amount: float = Field(ge=0)
    airline: Optional[str] = None
    flight_number: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    departure: Optional[str] = None
    #: Every leg (flight_number, airline, origin, destination, departure), so a rule on one leg of a
    #: connection applies; without them the gate judges the headline route only.
    segments: Optional[List[Dict[str, Any]]] = None


class PriceRequest(BaseModel):
    items: List[PriceItem] = Field(max_length=200)


class PricedItem(BaseModel):
    allowed: bool
    price: Optional[float] = None
    base_price: Optional[float] = None


class PriceResponse(BaseModel):
    items: List[PricedItem]


@router.post("/cached-search", response_model=CachedSearchResponse, summary="Cached offers only, never live")
async def cached_search(
    params: FlightSearchRequest,
    identity: Identity = Depends(current_identity),
) -> CachedSearchResponse:
    params.organization_id = identity.organization_id
    plan = await flight_search_service.plan_search(params)
    offers, cache = await flight_search_service.search_with_meta(params, plan, cache_only=True)
    return CachedSearchResponse(
        offers=[FlightOffer.model_validate(o) for o in offers],
        cache=CacheInfo(state=cache.state, max_age_seconds=cache.max_age_seconds, stale=cache.stale),
    )


@router.post("/price", response_model=PriceResponse, summary="The agency's price for fares read elsewhere")
async def price(
    body: PriceRequest,
    session: AsyncSession = Depends(get_db_session),
    identity: Identity = Depends(current_identity),
) -> PriceResponse:
    # The same resolution a search does: enabled suppliers, their markups, the gate's audience.
    plan = await flight_search_service.plan_for_organization(identity.organization_id, session)
    gate = await open_gate(plan.account_id)
    enabled = set(plan.suppliers) - _NEVER_PRICED
    out: List[PricedItem] = []
    for item in body.items:
        if item.supplier not in enabled or not _gate_allows(gate, item):
            out.append(PricedItem(allowed=False))
            continue
        markup: Dict = plan.markups.get(item.supplier) or {}
        out.append(PricedItem(
            allowed=True,
            price=organization_service.apply_markup(item.amount, markup),
            base_price=round(item.amount, 2),
        ))
    return PriceResponse(items=out)


def _gate_allows(gate, item: PriceItem) -> bool:
    """A named flight is judged leg by leg when its segments are sent, else on its headline route; an
    estimate names no flight and only its supplier's availability applies."""
    if item.flight_number is None:
        return True
    offer = {"airline": item.airline, "flight_number": item.flight_number, "origin": item.origin,
             "destination": item.destination, "departure": item.departure, "segments": item.segments or []}
    return gate.allows(offer, item.supplier)
