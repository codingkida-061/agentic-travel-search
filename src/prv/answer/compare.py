"""Flight comparison for the B2B Portal assistant, over verified options only.

- `airlines`: the cheapest verified option of each airline, cheapest first (at most MAX_AIRLINES).
- `same_flight`: a flight (airline, number, date, departure time) in one cabin sold by two or more
  suppliers, each supplier at its cheapest fare for it, cheapest first; every seller at the lowest price
  is marked. Fares of different cabins are never compared (economy against business is not a saving).
Supplier names are masked later, in the response contract, for agents without `supplier.view`.
"""

from __future__ import annotations

from collections import defaultdict

from prv.answer.compose import Comparison, SameFlight, Seller
from prv.schema import FlightOption

MAX_AIRLINES = 6


def compare(valid: list[FlightOption]) -> Comparison:
    ordered = sorted(valid, key=lambda o: (o.fare_per_pax, o.flight_date, o.segment_id))
    airlines: dict[str, FlightOption] = {}
    flights: dict[tuple, dict[str, int]] = defaultdict(dict)
    for option in ordered:
        airlines.setdefault(option.airline, option)
        sellers = flights[(option.airline, option.flight_number, option.flight_date, option.dep_time,
                           option.cabin)]
        sellers.setdefault(option.supplier, option.fare_per_pax)  # ordered: the first is that seller's cheapest
    same_flight = []
    for (airline, number, day, dep_time, cabin), sellers in flights.items():
        if len(sellers) < 2:
            continue
        lowest = min(sellers.values())
        same_flight.append(SameFlight(
            airline=airline, flight_number=number, flight_date=day, dep_time=dep_time, cabin=cabin,
            sellers=[Seller(supplier=name, fare_per_pax=price, cheapest=price == lowest)
                     for name, price in sorted(sellers.items(), key=lambda item: (item[1], item[0]))]))
    return Comparison(airlines=list(airlines.values())[:MAX_AIRLINES], same_flight=same_flight)
