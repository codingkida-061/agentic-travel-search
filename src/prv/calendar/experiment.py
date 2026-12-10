"""RQ4 experiment: price regret against the probe budget, per strategy and calendar source.

For every calendar and budget, a strategy probes days and keeps the cheapest valid one; regret is the
rupees above the window's true cheapest day. A run that probes no valid day counts as the calendar's
worst regret (dearest valid day minus cheapest) and is also reported as a miss. Random probing is
averaged over `random_repeats` seeded runs. Confidence intervals are 95% percentile bootstraps over
calendars. History for the prior is a route's earlier windows that end before the target starts.

    uv run python -m prv.calendar.experiment --windows data/bench/calendar_windows.jsonl --out artifacts/rq4
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

from prv.bench.calendar import read_windows
from prv.calendar.calendars import Calendar, from_windows, from_world, synthetic_calendars
from prv.calendar.probing import CoarseToFine, Exhaustive, PriorGuided, RandomOrder, run_probes
from prv.world.store import open_world

DEFAULT_LEVELS = (0.25, 0.5, 1.0, 2.0)
DEFAULT_BUDGETS = (1, 2, 3, 4, 5, 6, 7)


def history_for(target: Calendar, calendars: Sequence[Calendar]) -> list[Calendar]:
    return [c for c in calendars if c.route == target.route and c.end < target.start]


def _regret(cal: Calendar, run) -> int:
    if run.regret is not None:
        return run.regret
    valid = [p for p in cal.prices if p is not None]
    return max(valid) - min(valid)


def _bootstrap(values: list[float], draws: int, rng: random.Random) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return means[int(0.025 * (draws - 1))], means[int(0.975 * (draws - 1))]


def evaluate(calendars: Sequence[Calendar], strategies, budgets: Sequence[int], random_repeats: int = 20,
             bootstrap: int = 1000, seed: int = 0, require_history: bool = True) -> list[dict]:
    """One row per (strategy, budget). With `require_history`, only calendars that have history are
    scored, so every strategy is compared on the same calendars."""
    targets = [(c, history_for(c, calendars)) for c in calendars if c.true_min is not None]
    if require_history:
        targets = [(c, h) for c, h in targets if h]
    rows = []
    for strategy in strategies:
        repeats = random_repeats if strategy.name == "random" else 1
        for budget in budgets:
            regrets, pct, zero, misses = [], [], [], 0
            for index, (cal, history) in enumerate(targets):
                runs = [run_probes(cal, strategy, budget, history, random.Random(f"{seed}-{index}-{rep}"))
                        for rep in range(repeats)]
                per_run = [_regret(cal, run) for run in runs]
                regrets.append(sum(per_run) / repeats)
                pct.append(100 * regrets[-1] / cal.true_min)
                zero.append(sum(r == 0 for r in per_run) / repeats)
                misses += sum(not run.found for run in runs)
            low, high = _bootstrap(regrets, bootstrap, random.Random(seed))
            n = len(targets)
            rows.append({
                "strategy": strategy.name, "budget": budget, "calendars": n,
                "mean_regret": sum(regrets) / n if n else float("nan"), "ci_low": low, "ci_high": high,
                "mean_regret_pct": sum(pct) / n if n else float("nan"),
                "zero_regret_rate": sum(zero) / n if n else float("nan"),
                "miss_rate": misses / (n * repeats) if n else float("nan"),
            })
    return rows


def strategies():
    return [Exhaustive(), RandomOrder(), CoarseToFine(), PriorGuided()]


def _table(rows: list[dict]) -> str:
    header = ("| source | level | group | strategy | budget | calendars | mean regret (Rs) | 95% CI "
              "| % of cheapest | zero regret | misses |")
    out = [header, "|---|---|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['source']} | {r.get('level', '')} | {r.get('group', 'all')} | {r['strategy']} | "
                   f"{r['budget']} | {r['calendars']} | {r['mean_regret']:.0f} | {r['ci_low']:.0f}-{r['ci_high']:.0f} "
                   f"| {r['mean_regret_pct']:.2f} | {r['zero_regret_rate']:.2f} | {r['miss_rate']:.2f} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RQ4: regret against probe budget for each probing strategy")
    parser.add_argument("--windows", type=Path, default=Path("data/bench/calendar_windows.jsonl"))
    parser.add_argument("--world", type=Path, default=Path("data/world.db"))
    parser.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS))
    parser.add_argument("--routes", type=int, default=60)
    parser.add_argument("--weeks", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("artifacts/rq4"))
    args = parser.parse_args(argv)
    rows: list[dict] = []
    for level in args.levels:
        cals = synthetic_calendars(args.routes, args.weeks, level, args.seed)
        rows += [{"source": "synthetic", "level": level, **r}
                 for r in evaluate(cals, strategies(), args.budgets, bootstrap=args.bootstrap, seed=args.seed)]
    if args.windows.exists():
        real = from_windows(read_windows(args.windows))
        rows += [{"source": "real", **r} for r in evaluate(real, strategies(), args.budgets,
                                                            bootstrap=args.bootstrap, seed=args.seed,
                                                            require_history=False)]
        for group in sorted({c.group for c in real}):
            subset = [c for c in real if c.group == group]
            rows += [{"source": "real", "group": group, **r}
                     for r in evaluate(subset, strategies(), args.budgets, bootstrap=args.bootstrap,
                                       seed=args.seed, require_history=False)]
    if args.world.exists():
        world = from_world(open_world(args.world))
        rows += [{"source": "world", **r} for r in evaluate(world, strategies(), args.budgets,
                                                             bootstrap=args.bootstrap, seed=args.seed)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (args.out / "results.md").write_text(_table(rows), encoding="utf-8")
    print(_table([r for r in rows if r["budget"] in (1, 2, 3)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
