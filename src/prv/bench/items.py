"""Benchmark item format shared by every problem type, plus JSONL helpers and the route split."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BenchItem:
    item_id: str
    problem_type: str           # fare | calendar | policy | personalised | composite
    style: str                  # gds | loose | plain
    template: str               # e.g. "gds_a"; lets the test split hold out whole templates
    query: str
    plan: dict                  # the true SearchPlan, as JSON-ready dict
    satisfiable: bool
    gold_valid_ids: list[int] = field(default_factory=list)
    gold_best_id: int | None = None
    gold_best_price: int | None = None  # fare of the best option; equal-priced answers are equally optimal
    # Where the gold comes from: {"track": "simulated"}, or for the real tracks
    # {"track": "real", "search_ids": [...], "as_of": "YYYY-MM-DD", ...}. Systems must search the same
    # snapshot (search_ids) and read dates relative to as_of.
    context: dict = field(default_factory=dict)

    @property
    def route(self) -> str | None:
        """'DEL-DXB'; a composite plan takes its first routed step's route. None when the plan has no
        route (policy and personalised plans)."""
        for plan in (self.plan, *(self.plan.get("steps") or ())):
            if plan.get("origin") and plan.get("dest"):
                return f"{plan['origin']}-{plan['dest']}"
        return None


def write_jsonl(items: list[BenchItem], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(asdict(item), ensure_ascii=False) + "\n" for item in items)


def read_jsonl(path: Path | str) -> list[BenchItem]:
    with open(path, encoding="utf-8") as handle:
        return [BenchItem(**json.loads(line)) for line in handle if line.strip()]


def split_by_route(items: list[BenchItem], test_share: float = 0.3,
                   seed: int = 0) -> tuple[list[BenchItem], list[BenchItem]]:
    """(train_dev, test) with whole routes held out of training, so a model can't memorise routes.

    Items without a route would otherwise form one giant pseudo-route that lands wholly in train or
    wholly in test, so they are split item by item instead, `test_share` of each problem type."""
    rng = random.Random(seed)
    routes = sorted({item.route for item in items if item.route is not None})
    rng.shuffle(routes)
    test_routes = set(routes[: max(1, round(len(routes) * test_share))])
    in_test = [item.route in test_routes for item in items]
    for problem_type in sorted({item.problem_type for item in items if item.route is None}):
        unrouted = sorted((item.item_id, k) for k, item in enumerate(items)
                          if item.route is None and item.problem_type == problem_type)
        rng.shuffle(unrouted)
        for _, k in unrouted[: round(len(unrouted) * test_share)]:
            in_test[k] = True
    train = [item for item, held_out in zip(items, in_test, strict=True) if not held_out]
    test = [item for item, held_out in zip(items, in_test, strict=True) if held_out]
    return train, test
