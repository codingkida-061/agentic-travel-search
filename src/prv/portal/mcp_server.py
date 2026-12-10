"""The portal tools as an MCP server ("gt-portal").

The same four tools the travel agent uses in-process (`prv.portal.tools.PortalTools`), served over the
Model Context Protocol so any MCP-capable agent can use them:

    uv run python -m prv.portal.mcp_server                    # stdio, for a desktop MCP client
    uv run python -m prv.portal.mcp_server --transport http   # streamable HTTP on 127.0.0.1:8704

Every call acts for one signed-in travel agent. Over HTTP the caller sends the agent's portal token as
`Authorization: Bearer <token>`; over stdio the token comes from PRV_PORTAL_TOKEN. The portal checks it,
so the tools show that agency's prices and nothing the agent may not see. Settings: PRV_PORTAL_URL
(required), PRV_PORTAL_TOKEN (stdio), PRV_DATA_DIR (the offer store for the fare estimator and the
vector database for fare rules; both optional).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from prv.portal.client import NotSignedIn, PortalClient
from prv.portal.tools import PortalTools

SIGN_IN = "Sign in to the B2B Portal to use these tools."
_DESCRIPTIONS = {spec["function"]["name"]: spec["function"]["description"] for spec in PortalTools.specs()}


def _bearer(ctx: Context) -> str | None:
    """The caller's portal token from the HTTP request, or None (stdio and in-memory have no request)."""
    try:
        header = ctx.request_context.request.headers.get("authorization", "")
    except (AttributeError, LookupError, ValueError):
        return None
    return header[7:].strip() or None if header.lower().startswith("bearer ") else None


def build_server(tools_for: Callable[[str | None], PortalTools], host: str = "127.0.0.1", port: int = 8704) -> FastMCP:
    server = FastMCP("gt-portal", instructions="Flight fares, supplier comparison, fare calendar and fare rules "
                     "of the B2B Portal, for the signed-in travel agent. Prices are the agency's own.",
                     host=host, port=port)

    def tools(ctx: Context) -> PortalTools:
        try:
            return tools_for(_bearer(ctx))
        except NotSignedIn:
            raise ToolError(SIGN_IN) from None

    @server.tool(description=_DESCRIPTIONS["search_fares"])
    def search_fares(origin: str, dest: str, date: str, ctx: Context, adults: int = 1, children: int = 0,
                     infants: int = 0, max_price_per_person: int | None = None, baggage_kg: int | None = None,
                     airline: str | None = None, live: bool = True) -> dict:
        return tools(ctx).search_fares(origin, dest, date, adults, children, infants, max_price_per_person,
                                       baggage_kg, airline, live)

    @server.tool(description=_DESCRIPTIONS["compare_suppliers"])
    def compare_suppliers(origin: str, dest: str, date: str, ctx: Context, adults: int = 1, children: int = 0,
                          infants: int = 0, live: bool = True) -> dict:
        return tools(ctx).compare_suppliers(origin, dest, date, adults, children, infants, live)

    @server.tool(description=_DESCRIPTIONS["fare_calendar"])
    def fare_calendar(origin: str, dest: str, start_date: str, ctx: Context, days: int = 7, adults: int = 1) -> dict:
        return tools(ctx).fare_calendar(origin, dest, start_date, days, adults)

    @server.tool(description=_DESCRIPTIONS["fare_rules_search"])
    def fare_rules_search(query: str, ctx: Context, carrier: str | None = None) -> dict:
        return tools(ctx).fare_rules_search(query, carrier)

    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the B2B Portal tools over MCP")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--port", type=int, default=8704)
    args = parser.parse_args(argv)
    url = os.environ.get("PRV_PORTAL_URL")
    if not url:
        parser.error("PRV_PORTAL_URL is not set (the portal backend, e.g. http://127.0.0.1:8000)")
    client = PortalClient(url)
    estimator = None
    store = Path(os.environ.get("PRV_DATA_DIR", "data")) / "interim" / "offers.db"
    if store.exists():
        from prv.estimate.fares import FareEstimator, load_samples

        estimator = FareEstimator(load_samples(store, store.parent / "estimator_samples.json"))

    rules = None
    vector_db = store.parent / "vector_db"
    if vector_db.exists():  # built by `python -m prv.rules.vector_store`
        from prv.rules.dense import FastEmbedder
        from prv.rules.vector_store import StoreRetriever, VectorStore, rules_tool

        rules = rules_tool(StoreRetriever(VectorStore(vector_db, FastEmbedder())))

    def tools_for(token: str | None) -> PortalTools:
        token = token or os.environ.get("PRV_PORTAL_TOKEN")
        if not token:
            raise NotSignedIn("no token")
        return PortalTools(client, client.me(token), estimator=estimator, rules=rules)

    build_server(tools_for, port=args.port).run("streamable-http" if args.transport == "http" else "stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
