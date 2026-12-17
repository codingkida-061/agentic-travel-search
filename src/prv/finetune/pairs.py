"""Planner training, development and test items (design 5.2, Phase 6).

Routes are held out as unordered airport pairs, so a route and its reverse land in the same split. Every
route of the real fare track is a test route. Train and development items use the train templates; test
items use the benchmark test templates; fresh items use the fresh templates, which neither the training
data nor the rule-based planner has seen (see prv.finetune.render). Test and fresh items share the held-out
routes. Gold plans are known by construction: each item is rendered from its plan.

    uv run python -m prv.finetune.pairs --offers data/interim/offers.db --bench data/bench --out data/finetune
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import string
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path

from prv.bench.fare import BAGGAGE_STEPS
from prv.bench.items import BenchItem, read_jsonl, write_jsonl
from prv.bench.real_fare import place_name
from prv.finetune.render import SPLIT_TEMPLATES, TEMPLATES, PlanSpec, Template
from prv.normalize.airports import default_resolver
from prv.planners.rule_based import GROUP_SIZE
from prv.schema import Pax, PlanType, SearchPlan
from prv.tools.offer_search import offer_airlines, offer_airports, open_offers

Route = tuple[str, str]

FIRST_TODAY, LAST_TODAY = date(2026, 9, 1), date(2027, 4, 30)
MAX_DAYS_AHEAD = 120
SET_SHARE = 0.3  # chance that each optional constraint (budget, baggage, airline, flex, earliest) is set
TRAIN_MIX = {"fare": 0.5, "composite": 0.2, "policy": 0.2, "personalised": 0.1}
COMPOSITE_SHAPES = (("rules", 0.5), ("group", 0.25), ("alternative", 0.25))
ADULT_WEIGHTS = (30, 25, 10, 10, 5, 5, 5, 5, 5)  # 1-9 adults; most real searches are for one or two
BRANDS = ("SAVER", "FLEXI", "VALUE", "ECO LITE", "COMFORT", "CLASSIC", "FLEX PLUS", "BASIC")
_PLACEHOLDER = "?"  # a policy step needs a question before rendering; it becomes the query afterwards


def split_routes(airports: Sequence[str], reserved: Iterable[Route], n_extra_test: int, n_dev: int,
                 seed: int) -> dict[str, set[Route]]:
    """Directed routes per split. `reserved` pairs go to test, plus `n_extra_test` random pairs."""
    pairs = {tuple(sorted(pair)) for pair in itertools.combinations(sorted(set(airports)), 2)}
    held = {tuple(sorted(route)) for route in reserved}
    free = sorted(pairs - held)
    if n_extra_test + n_dev > len(free):
        raise ValueError(f"{n_extra_test + n_dev} held-out pairs asked for, only {len(free)} available")
    random.Random(seed).shuffle(free)
    unordered = {"test": held | set(free[:n_extra_test]),
                 "dev": set(free[n_extra_test:n_extra_test + n_dev]),
                 "train": set(free[n_extra_test + n_dev:])}
    return {split: {route for a, b in pairs_ for route in ((a, b), (b, a))} for split, pairs_ in unordered.items()}


def _type_counts(split: str, n: int) -> dict[str, int]:
    if split in ("test", "fresh"):
        counts = dict.fromkeys(TRAIN_MIX, n // 4)
    else:
        counts = {kind: round(n * share) for kind, share in TRAIN_MIX.items()}
    counts["fare"] += n - sum(counts.values())
    return counts


def _fare_code(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return rng.choice(BRANDS)
    rest = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(rng.randint(5, 7)))
    return rng.choice(string.ascii_uppercase) + rest


class _Sampler:
    def __init__(self, split: str, routes: set[Route], airlines: Sequence[str], names: Callable[[str], str],
                 rng: random.Random) -> None:
        self.test = split == "test"  # the benchmark test templates cannot write infants or "earliest"
        self.templates = TEMPLATES[SPLIT_TEMPLATES[split]]
        self.routes = sorted(routes)
        self.airlines = sorted(airlines)
        self.names = names
        self.rng = rng

    def _maybe(self) -> bool:
        return self.rng.random() < SET_SHARE

    def fare(self, today: date, group: bool = False) -> SearchPlan:
        rng = self.rng
        origin, dest = rng.choice(self.routes)
        if group:
            adt, chd = rng.randint(GROUP_SIZE, GROUP_SIZE + 5), 0
        else:
            adt = rng.choices(range(1, 10), weights=ADULT_WEIGHTS)[0]
            chd = min(rng.randint(1, 2), GROUP_SIZE - 1 - adt) if rng.random() < 0.25 else 0
        inf = min(rng.randint(1, 2), adt) if not self.test and rng.random() < 0.15 else 0
        return SearchPlan(
            type=PlanType.FARE, origin=origin, dest=dest,
            date=today + timedelta(days=rng.randint(1, MAX_DAYS_AHEAD)),
            date_flex_days=rng.choice((1, 2, 3)) if self._maybe() else 0,
            pax=Pax(adt=adt, chd=chd, inf=inf),
            max_price_per_pax=rng.randrange(2000, 60001, 500) if self._maybe() else None,
            baggage_kg=rng.choice(BAGGAGE_STEPS) if self._maybe() else None,
            airline=rng.choice(self.airlines) if self._maybe() else None,
            sort="departure" if not self.test and self._maybe() else "price",
        )

    def spec(self, kind: str, today: date) -> tuple[PlanSpec, Template]:
        rng = self.rng
        if kind == "policy":
            plan = SearchPlan(type=PlanType.POLICY, question=_PLACEHOLDER)
            spec = PlanSpec(plan, carrier=rng.choice(self.airlines), fare_code=_fare_code(rng))
            return spec, rng.choice(self.templates["policy"])
        if kind == "personalised":
            plan = SearchPlan(type=PlanType.PERSONALISED, agency_id=f"AG{rng.randint(10000, 99999)}")
            return PlanSpec(plan), rng.choice(self.templates["personalised"])
        if kind == "fare":
            plan = self.fare(today)
            template = rng.choice(self.templates["fare"])
        else:
            shape = rng.choices([s for s, _ in COMPOSITE_SHAPES], weights=[w for _, w in COMPOSITE_SHAPES])[0]
            steps = [self.fare(today, group=shape == "group")]
            if shape == "rules":
                steps.append(SearchPlan(type=PlanType.POLICY, question=_PLACEHOLDER))
            plan = SearchPlan(type=PlanType.COMPOSITE, steps=steps)
            template = rng.choice([t for t in self.templates["composite"] if t.shape == shape])
        fare = plan.steps[0] if plan.steps else plan
        return PlanSpec(plan, origin_name=self.names(fare.origin), dest_name=self.names(fare.dest)), template


def _with_question(plan: SearchPlan, query: str) -> SearchPlan:
    if plan.type is PlanType.POLICY:
        return plan.model_copy(update={"question": query})
    if plan.steps:
        return plan.model_copy(update={"steps": [_with_question(step, query) for step in plan.steps]})
    return plan


def build_items(split: str, routes: set[Route], n: int, airlines: Sequence[str], names: Callable[[str], str],
                seed: int) -> list[BenchItem]:
    rng = random.Random(seed)
    sampler = _Sampler(split, routes, airlines, names, rng)
    kinds = [kind for kind, count in _type_counts(split, n).items() for _ in range(count)]
    rng.shuffle(kinds)
    items: list[BenchItem] = []
    seen: set[str] = set()
    for kind in kinds:
        for _ in range(100):
            today = FIRST_TODAY + timedelta(days=rng.randint(0, (LAST_TODAY - FIRST_TODAY).days))
            spec, template = sampler.spec(kind, today)
            query = template.render(spec)
            if query not in seen:
                break
        else:
            raise RuntimeError(f"no new {kind} query after 100 tries; too few routes for {n} items?")
        seen.add(query)
        plan = _with_question(spec.plan, query)
        items.append(BenchItem(
            item_id=f"planner-{split}-{seed}-{len(items):05d}", problem_type=kind, style=template.style,
            template=template.name, query=query, plan=plan.model_dump(mode="json"), satisfiable=True,
            context={"track": "planner", "split": split, "today": today.isoformat()},
        ))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build planner train/dev/test items")
    parser.add_argument("--offers", type=Path, default=Path("data/interim/offers.db"))
    parser.add_argument("--bench", type=Path, default=Path("data/bench"))
    parser.add_argument("--out", type=Path, default=Path("data/finetune"))
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-dev", type=int, default=200)
    parser.add_argument("--n-test", type=int, default=600)
    parser.add_argument("--n-fresh", type=int, default=600)
    parser.add_argument("--extra-test-pairs", type=int, default=300)
    parser.add_argument("--dev-pairs", type=int, default=150)
    args = parser.parse_args()

    resolver = default_resolver()
    conn = open_offers(args.offers)
    served = {code for code in offer_airports(conn) if resolver.is_code(code)}
    airlines = sorted(code for code in offer_airlines(conn) if len(code) == 2)
    reserved = {tuple(item.route.split("-")) for item in read_jsonl(args.bench / "real_fare.jsonl") if item.route}
    routes = split_routes(sorted(served), reserved, args.extra_test_pairs, args.dev_pairs, args.seed)
    names = {code: place_name(resolver, code, served) for code in served | {c for r in reserved for c in r}}

    meta = {"seed": args.seed, "airports": len(served), "airlines": len(airlines),
            "routes": {split: len(r) for split, r in routes.items()},
            "real_fare_routes_in_test": sum(route in routes["test"] for route in reserved),
            "templates": {split: sorted(t.name for ts in TEMPLATES[split].values() for t in ts)
                          for split in TEMPLATES}}
    sizes = {"train": args.n_train, "dev": args.n_dev, "test": args.n_test, "fresh": args.n_fresh}
    for offset, (split, n) in enumerate(sizes.items()):
        split_routes_ = routes["test" if split == "fresh" else split]
        items = build_items(split, split_routes_, n, airlines, lambda code: names.get(code, code), args.seed + offset)
        write_jsonl(items, args.out / f"planner_{split}.jsonl")
        meta[split] = dict(Counter(item.problem_type for item in items))
    (args.out / "pairs.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "templates"}, indent=2))


if __name__ == "__main__":
    main()
