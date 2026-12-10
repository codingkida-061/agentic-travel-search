"""Run the pipeline over a benchmark file and score each answer against its gold.

    uv run python -m prv.agent.run --bench data/bench/real_fare.jsonl --offers data/interim/offers.db \\
        --out artifacts/runs/real_fare_prv.jsonl

The planner is the rule-based one (Phase 1); each real item gets an agent over its own snapshot
(`context.search_ids`) that reads dates relative to `context.as_of`. Scores:
- violations: answered "ok" with a flight that breaks the TRUE plan (the headline invalid-answer count)
- ok_correct / ok_wrong_price: an "ok" answer at the gold best price, or at another price
- abstention precision and recall: an item counts as declined when the status is not "ok"
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path

from prv.agent.graph import PRVAgent
from prv.agent.tools import OfferFareTool
from prv.answer.compose import AnswerStatus
from prv.bench.items import BenchItem, read_jsonl
from prv.calendar.probing import CoarseToFine, Exhaustive, PriorGuided, RandomOrder
from prv.planners.rule_based import RuleBasedPlanner
from prv.reflect.ladder import load_nearby
from prv.schema import SearchPlan
from prv.tools.offer_search import offer_airlines, offer_airports, open_offers
from prv.verify.constraints import satisfies

STRATEGIES = {s.name: s for s in (Exhaustive(), RandomOrder(), CoarseToFine(), PriorGuided())}


def real_agent_factory(conn, strategy=None, probe_budget: int | None = None,
                       nearby: dict[str, list[str]] | None = None) -> Callable[[BenchItem], PRVAgent]:
    served, airlines = offer_airports(conn), offer_airlines(conn)
    nearby = load_nearby() if nearby is None else nearby

    def make(item: BenchItem) -> PRVAgent:
        planner = RuleBasedPlanner(served, date.fromisoformat(item.context["as_of"]), airlines=airlines)
        return PRVAgent(planner, OfferFareTool(conn, item.context["search_ids"]), nearby=nearby,
                        strategy=strategy, probe_budget=probe_budget)

    return make


def run_items(items: list[BenchItem], make_agent: Callable[[BenchItem], PRVAgent]) -> list[dict]:
    rows = []
    for item in items:
        started = time.perf_counter()
        answer = make_agent(item).ask(item.query)
        gold_plan = SearchPlan.model_validate(item.plan)
        rows.append({
            "item_id": item.item_id, "problem_type": item.problem_type, "template": item.template,
            "satisfiable": item.satisfiable, "status": answer.status.value,
            "planned_right": answer.asked == gold_plan,
            "best_id": answer.best.segment_id if answer.best else None,
            "best_price": answer.best.fare_per_pax if answer.best else None,
            "gold_best_id": item.gold_best_id, "gold_best_price": item.gold_best_price,
            "satisfies_gold": satisfies(gold_plan, answer.best) if answer.best else None,
            "relaxations": answer.relaxations, "missed": answer.missed,
            "searches": sum(step.node == "fare_search" for step in answer.trace),
            "probes": answer.calendar.probes_used if answer.calendar else 0,
            "ms": round((time.perf_counter() - started) * 1000, 2),
        })
    return rows


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == AnswerStatus.OK.value]
    unsat = [r for r in rows if not r["satisfiable"]]
    declined = [r for r in rows if r["status"] != AnswerStatus.OK.value]
    both = [r for r in declined if not r["satisfiable"]]
    ms = sorted(r["ms"] for r in rows)
    return {
        "items": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "planned_right": sum(r["planned_right"] for r in rows),
        "ok_correct": sum(r["best_price"] == r["gold_best_price"] for r in ok),
        "ok_wrong_price": sum(r["best_price"] != r["gold_best_price"] for r in ok),
        "violations": sum(not r["satisfies_gold"] for r in ok),
        "abstention_precision": len(both) / len(declined) if declined else None,
        "abstention_recall": len(both) / len(unsat) if unsat else None,
        "relaxed_on_satisfiable": sum(r["status"] == "relaxed" and r["satisfiable"] for r in rows),
        "mean_searches": sum(r["searches"] for r in rows) / len(rows) if rows else None,
        "median_ms": ms[len(ms) // 2] if ms else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the PRV pipeline over a benchmark file")
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--offers", type=Path, default=Path("data/interim/offers.db"))
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), default=None,
                        help="probe calendar plans (flex >= 3) with this strategy instead of one wide search")
    parser.add_argument("--probe-budget", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    conn = open_offers(args.offers)
    strategy = STRATEGIES[args.strategy] if args.strategy else None
    rows = run_items(read_jsonl(args.bench), real_agent_factory(conn, strategy, args.probe_budget))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = summarise(rows)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
