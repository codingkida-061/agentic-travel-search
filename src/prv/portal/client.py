"""HTTP client for the B2B Portal backend (gt-portal-backend), always called with the agent's own token.

    me(token)            GET  /api/v1/auth/me                 -> Agent (who is asking, what they may see)
    cached_search(...)   POST /api/v1/assistant/cached-search -> offers from the portal's search cache only
    price(token, items)  POST /api/v1/assistant/price         -> the agency's price for fares read elsewhere

None of these runs a live supplier search: the portal answers cached-search from its cache or not at
all. A refused token is `NotSignedIn`; a timeout, an outage or a server error is `PortalUnavailable`, so
the assistant can say which. The token is sent as a bearer header and never logged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import httpx

TIMEOUT_S = 10.0
LIVE_TIMEOUT_S = 90.0  # a cold fan-out across every supplier
PRICE_CHUNK = 200  # the portal's limit per price request


class NotSignedIn(Exception):
    """The portal refused the token (expired, revoked or missing)."""


class PortalUnavailable(Exception):
    """The portal did not answer in time or answered with a server error."""


class PortalRejected(Exception):
    """The portal refused the request itself: 422 (e.g. a party larger than its search allows) or 404
    (this backend does not have the assistant endpoints)."""


@dataclass(frozen=True)
class Agent:
    user_id: int
    organization_id: int
    permissions: frozenset[str]
    token: str

    @property
    def can_see_supplier(self) -> bool:
        return "supplier.view" in self.permissions


@dataclass
class CachedSearch:
    offers: list[dict]
    max_age_seconds: int | None


@dataclass
class PriceItem:
    supplier: str
    amount: float
    airline: str | None = None
    flight_number: str | None = None
    origin: str | None = None
    destination: str | None = None
    departure: str | None = None
    segments: list[dict] | None = None  # every leg, for the supply gate


@dataclass
class PricedItem:
    allowed: bool
    price: float | None
    base_price: float | None


class PortalClient:
    def __init__(self, base_url: str, timeout: float = TIMEOUT_S, transport: httpx.BaseTransport | None = None) -> None:
        # one client for every request: httpx.Client is safe to share between the server's worker threads
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    def _call(self, method: str, path: str, token: str, body: dict | None = None) -> dict:
        try:
            response = self._http.request(method, path, json=body, headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as error:
            raise PortalUnavailable(type(error).__name__) from None  # never the request (it holds the token)
        if response.status_code in (401, 403):
            raise NotSignedIn(str(response.status_code))
        if response.status_code in (404, 422):
            raise PortalRejected(f"portal answered {response.status_code}")
        if response.status_code >= 400:
            raise PortalUnavailable(f"portal answered {response.status_code}")
        return response.json()

    def me(self, token: str) -> Agent:
        body = self._call("GET", "/api/v1/auth/me", token)
        return Agent(user_id=int(body["id"]), organization_id=int(body["organization_id"]),
                     permissions=frozenset(body.get("permissions") or ()), token=token)

    def cached_search(self, token: str, origin: str, dest: str, day: date, adults: int, children: int = 0,
                      infants: int = 0, cabin: str = "Economy") -> CachedSearch:
        # the key fields the portal's own search page sends, so the cache key matches agents' searches
        body = {"trip_type": 0, "origin": origin, "destination": dest, "departure_date": day.isoformat(),
                "adult": adults, "children": children, "infants": infants, "cabin_class": cabin}
        try:
            result = self._call("POST", "/api/v1/assistant/cached-search", token, body)
        except PortalRejected:
            return CachedSearch(offers=[], max_age_seconds=None)  # a search the portal cannot run has no cache
        return CachedSearch(offers=list(result.get("offers") or []),
                            max_age_seconds=(result.get("cache") or {}).get("max_age_seconds"))

    def live_search(self, token: str, origin: str, dest: str, day: date, adults: int, children: int = 0,
                    infants: int = 0, provider: str | None = None, cabin: str = "Economy") -> list[dict]:
        """The portal's own search (`POST /flights/search`): cache-backed, live on a miss, priced for the
        agency. `provider="oms"` narrows it to Fixed Departures. A cold search takes 25-40 s."""
        body = {"trip_type": 0, "origin": origin, "destination": dest, "departure_date": day.isoformat(),
                "adult": adults, "children": children, "infants": infants, "cabin_class": cabin}
        if provider:
            body["provider"] = provider
        try:
            response = self._http.post("/api/v1/flights/search", json=body, timeout=LIVE_TIMEOUT_S,
                                       headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as error:
            raise PortalUnavailable(type(error).__name__) from None
        if response.status_code in (401, 403):
            raise NotSignedIn(str(response.status_code))
        if response.status_code == 422:
            return []
        if response.status_code >= 400:
            raise PortalUnavailable(f"portal answered {response.status_code}")
        offers = response.json()
        return offers if isinstance(offers, list) else []

    def price(self, token: str, items: list[PriceItem]) -> list[PricedItem]:
        priced: list[PricedItem] = []
        for start in range(0, len(items), PRICE_CHUNK):
            chunk = [asdict(item) for item in items[start:start + PRICE_CHUNK]]
            try:
                result = self._call("POST", "/api/v1/assistant/price", token, {"items": chunk})
            except PortalRejected as error:  # no pricing endpoint: never fall back to unpriced fares
                raise PortalUnavailable(str(error)) from None
            priced += [PricedItem(allowed=bool(p["allowed"]), price=p.get("price"), base_price=p.get("base_price"))
                       for p in result["items"]]
        return priced
