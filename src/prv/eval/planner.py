"""Planner evaluation for RQ3: plan accuracy of the rule-based, prompted and fine-tuned planners.

Every system is scored from a prediction file `pred_<system>.jsonl` with rows {"item_id", "raw", "seconds"};
`raw` is the model's reply (or, for the rule planner, its plan as compact JSON). An unreadable reply is an
invalid plan, and a missing item counts as wrong, never as skipped.

- exact: the whole plan matches the gold plan (policy questions ignored: every planner copies the query).
- fields: accuracy on the fare part (the plan itself, or the first fare step of a composite), for items whose
  gold plan has one.
- statistics: exact (Clopper-Pearson) intervals; exact McNemar against the fine-tuned 1.5B on paired items.

    uv run python -m prv.eval.planner rule --offers data/interim/offers.db --out artifacts/planner/pred_rule.jsonl
    uv run python -m prv.eval.planner score --pred-dir artifacts/planner --out artifacts/planner/summary.json
    uv run python -m prv.eval.planner latency --gguf artifacts/planner/planner-1.5b-q4_k_m.gguf --n 50
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from prv.eval.systems import mcnemar_p
from prv.finetune.export import EvalItem, eval_items
from prv.planners.plan_json import from_output, to_target
from prv.planners.rule_based import PlanningError, RuleBasedPlanner
from prv.schema import PlanType, SearchPlan

FIELDS = ("origin", "dest", "date", "date_flex_days", "pax", "max_price_per_pax", "baggage_kg", "airline", "sort")
BASELINE = "qwen1.5b_lora"
_NO_QUESTION = {"question": True, "steps": {"__all__": {"question"}}}


def _fare_part(plan: SearchPlan) -> SearchPlan | None:
    if plan.type is PlanType.FARE:
        return plan
    return next((step for step in plan.steps if step.type is PlanType.FARE), None)


def score_plan(pred: SearchPlan | None, gold: SearchPlan) -> dict[str, bool | None]:
    gold_fare = _fare_part(gold)
    if pred is None:
        return {"valid": False, "exact": False, "type": False,
                **dict.fromkeys(FIELDS, False if gold_fare is not None else None)}
    scores: dict[str, bool | None] = {
        "valid": True,
        "exact": pred.model_dump(mode="json", exclude=_NO_QUESTION) == gold.model_dump(mode="json", exclude=_NO_QUESTION),
        "type": pred.type == gold.type,
    }
    pred_fare = _fare_part(pred)
    for field in FIELDS:
        if gold_fare is None:
            scores[field] = None
        else:
            scores[field] = pred_fare is not None and getattr(pred_fare, field) == getattr(gold_fare, field)
    return scores


def load_predictions(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["item_id"] in rows:
                raise ValueError(f"duplicate item_id {row['item_id']!r} in {path}")
            rows[row["item_id"]] = row
    return rows


def score_system(items: list[EvalItem], preds: dict[str, dict]) -> list[dict]:
    rows = []
    for track, item, _today in items:
        pred_row = preds.get(item.item_id)
        pred = None
        if pred_row is not None:
            try:
                pred = from_output(pred_row["raw"], item.query)
            except PlanningError:
                pred = None
        rows.append({"item_id": item.item_id, "track": track, "missing": pred_row is None,
                     "seconds": None if pred_row is None else pred_row.get("seconds"),
                     **score_plan(pred, SearchPlan.model_validate(item.plan))})
    return rows


def rule_predictions(items: list[EvalItem], served: set[str], airlines: set[str]) -> list[dict]:
    planners: dict = {}
    rows = []
    for _track, item, today in items:
        planner = planners.setdefault(today, RuleBasedPlanner(served, today, airlines=airlines))
        started = time.perf_counter()
        try:
            raw = to_target(planner.plan(item.query))
        except ValueError:  # PlanningError, or a plan the schema refuses
            raw = ""
        rows.append({"item_id": item.item_id, "raw": raw, "seconds": round(time.perf_counter() - started, 6)})
    return rows


def _binom_log_pmf(i: int, n: int, p: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)


def _tail_at_least(k: int, n: int, p: float) -> float:
    return sum(math.exp(_binom_log_pmf(i, n, p)) for i in range(k, n + 1))


def _bisect(fn, target: float, increasing: bool) -> float:
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if (fn(mid) < target) == increasing:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact 95% interval for k successes in n trials; it does not collapse at 0% or 100%."""
    if n == 0:
        return float("nan"), float("nan")
    lower = 0.0 if k == 0 else _bisect(lambda p: _tail_at_least(k, n, p), alpha / 2, increasing=True)
    upper = 1.0 if k == n else _bisect(lambda p: 1 - _tail_at_least(k + 1, n, p), alpha / 2, increasing=False)
    return lower, upper


def _rate(values: list) -> float | None:
    known = [v for v in values if v is not None]
    return sum(map(bool, known)) / len(known) if known else None


def summarise(rows_by_system: dict[str, list[dict]], baseline: str = BASELINE) -> list[dict]:
    table = []
    for system, rows in sorted(rows_by_system.items()):
        for track in sorted({r["track"] for r in rows}):
            sel = [r for r in rows if r["track"] == track]
            exact = sum(r["exact"] for r in sel)
            seconds = [r["seconds"] for r in sel if r["seconds"] is not None]
            p_value = None
            if baseline in rows_by_system and system != baseline:
                base = {r["item_id"]: r["exact"] for r in rows_by_system[baseline] if r["track"] == track}
                paired = [r for r in sel if r["item_id"] in base]
                p_value = mcnemar_p([base[r["item_id"]] for r in paired], [r["exact"] for r in paired])
            table.append({
                "system": system, "track": track, "n": len(sel), "exact": exact / len(sel),
                "exact_ci": clopper_pearson(exact, len(sel)), "valid": _rate([r["valid"] for r in sel]),
                "type": _rate([r["type"] for r in sel]), **{f: _rate([r[f] for r in sel]) for f in FIELDS},
                "missing": sum(r["missing"] for r in sel),
                "median_s": statistics.median(seconds) if seconds else None, "mcnemar_p": p_value,
            })
    return table


def measure_latency(planner, queries: Sequence[str]) -> dict:
    times = []
    for query in queries:
        started = time.perf_counter()
        try:
            planner.plan(query)
        except PlanningError:
            pass
        times.append(time.perf_counter() - started)
    ordered = sorted(times)
    return {"n": len(times), "median_s": statistics.median(times),
            "p90_s": ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)]}


def _print_table(table: list[dict]) -> None:
    def pct(value):
        return "  -  " if value is None else f"{100 * value:5.1f}"
    print(f"{'system':20s} {'track':13s} {'n':>5s} {'exact':>6s} {'95% CI':>14s} {'valid':>6s} {'type':>6s} "
          f"{'McNemar p':>10s}")
    for row in table:
        low, high = row["exact_ci"]
        p_value = "" if row["mcnemar_p"] is None else f"{row['mcnemar_p']:.3g}"
        print(f"{row['system']:20s} {row['track']:13s} {row['n']:5d} {pct(row['exact'])} "
              f"[{100 * low:5.1f},{100 * high:5.1f}] {pct(row['valid'])} {pct(row['type'])} {p_value:>10s}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Planner evaluation (RQ3)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("rule", "score", "latency"):
        command = sub.add_parser(name)
        command.add_argument("--bench", type=Path, default=Path("data/bench"))
        command.add_argument("--finetune", type=Path, default=Path("data/finetune"))
    sub.choices["rule"].add_argument("--offers", type=Path, default=Path("data/interim/offers.db"))
    sub.choices["rule"].add_argument("--out", type=Path, default=Path("artifacts/planner/pred_rule.jsonl"))
    sub.choices["score"].add_argument("--pred-dir", type=Path, default=Path("artifacts/planner"))
    sub.choices["score"].add_argument("--out", type=Path, default=Path("artifacts/planner/summary.json"))
    sub.choices["latency"].add_argument("--gguf", type=Path, required=True)
    sub.choices["latency"].add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    items = eval_items(args.bench, args.finetune)

    if args.command == "rule":
        from prv.tools.offer_search import offer_airlines, offer_airports, open_offers

        conn = open_offers(args.offers)
        airlines = {code for code in offer_airlines(conn) if len(code) == 2}
        rows = rule_predictions(items, offer_airports(conn), airlines)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {len(rows)} rule-planner predictions to {args.out}")
    elif args.command == "score":
        scored = {}
        for path in sorted(args.pred_dir.glob("pred_*.jsonl")):
            scored[path.stem.removeprefix("pred_")] = score_system(items, load_predictions(path))
        table = summarise(scored)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
        with open(args.out.with_name("scored_items.jsonl"), "w", encoding="utf-8") as handle:
            for system, rows in scored.items():
                handle.writelines(json.dumps({"system": system, **r}, default=str) + "\n" for r in rows)
        _print_table(table)
    else:
        from prv.llm.chat import LlamaCppChat
        from prv.planners.llm_planner import LLMPlanner

        tests = [(item, today) for track, item, today in items if track == "planner_test"][: args.n]
        chat = LlamaCppChat(model_path=args.gguf, n_threads=4)
        planner = LLMPlanner(chat, tests[0][1])
        result = measure_latency(planner, [item.query for item, _ in tests])
        result["model_mb"] = round(args.gguf.stat().st_size / 1e6, 1)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
