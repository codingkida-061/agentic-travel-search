"""Compare PRV with the baselines on the real fare and policy tracks (design 7.1-7.2).

Every system answers in the shared final format and every answer is scored the same way:
- fare: the named offer is looked up in the request's own snapshot. `invented_id` when it is not there;
  `invalid` when it breaks the TRUE plan (the headline invalid-answer count); `correct` when it is the
  cheapest valid offer (gold price) on a satisfiable item, or an abstention on an unsatisfiable one.
- policy: `correct` when the label (and amount) matches the structured gold, or when the system abstains
  on a "not stated" item; `wrong_assertion` when it asserts anything else.
PRV's relaxed fare answers say they do not meet the request, so they count as declining it.

Items are a seeded, stratified sample (the local model is slow on a CPU); rows are written as they come,
so a stopped run resumes. Summary: rates with 95% bootstrap intervals, LLM cost per item, and an exact
McNemar test of each system against PRV on paired correctness.

    uv run python -m prv.eval.systems --fare-n 40 --policy-n 40 --out artifacts/systems
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from prv.baselines.common import SystemAnswer
from prv.bench.items import BenchItem, read_jsonl
from prv.rules.ground import numbers_in
from prv.schema import SearchPlan
from prv.tools.offer_search import snapshot_options
from prv.verify.constraints import satisfies

LABELLED_KINDS = {"refundable", "cancel_allowed", "change_allowed", "penalty_amount"}
# Labels that state the same fact as the gold, for every system alike (kind, gold label) -> accepted labels.
# Conservative: a refund label says nothing about date changes, and "allowed" does not say whether a charge
# applies, so it never stands for partially_refundable or refundable.
EQUIVALENT = {
    ("refundable", "non_refundable"): {"non_refundable", "not_allowed"},
    ("cancel_allowed", "allowed"): {"allowed", "refundable", "partially_refundable"},
    ("cancel_allowed", "not_allowed"): {"not_allowed", "non_refundable"},
}
POLICY_AS_OF = date(2026, 10, 1)  # policy items have no snapshot date; nothing in them is relative to it

System = Callable[[BenchItem], tuple[SystemAnswer, dict]]


# ---- sampling and gold ------------------------------------------------------------------------------


def _stratified(items: list[BenchItem], n: int, key, rng: random.Random) -> list[BenchItem]:
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    keys = sorted(groups, key=str)
    quotas = {k: len(groups[k]) * n / len(items) for k in keys}
    take = {k: math.floor(q) for k, q in quotas.items()}
    for k in sorted(keys, key=lambda k: quotas[k] - take[k], reverse=True)[: n - sum(take.values())]:
        take[k] += 1
    out = []
    for k in keys:
        pool = sorted(groups[k], key=lambda i: i.item_id)
        out += rng.sample(pool, min(take[k], len(pool)))
    return sorted(out, key=lambda i: i.item_id)


def _scorable_policy(item: BenchItem) -> bool:
    return not item.satisfiable or item.context["kind"] in LABELLED_KINDS


def sample_items(fare: list[BenchItem], policy: list[BenchItem], fare_n: int, policy_n: int,
                 seed: int = 0) -> list[BenchItem]:
    rng = random.Random(seed)
    policy = [i for i in policy if _scorable_policy(i)]
    return (_stratified(fare, min(fare_n, len(fare)), lambda i: i.satisfiable, rng)
            + _stratified(policy, min(policy_n, len(policy)), lambda i: (i.context["kind"], i.satisfiable), rng))


def gold_label(item: BenchItem) -> tuple[str, str | None] | None:
    """(label, amount) a correct answer gives, or None when the right answer is to abstain."""
    if not item.satisfiable:
        return None
    kind, answer = item.context["kind"], item.context["answer"]
    if kind == "refundable":
        return answer, None
    if kind in ("cancel_allowed", "change_allowed"):
        return ("allowed" if answer == "allowed" else "not_allowed"), None
    if kind == "penalty_amount":
        return "amount", answer
    return None


# ---- scoring ----------------------------------------------------------------------------------------


def _same_amount(predicted: str | None, gold: str) -> bool:
    if not predicted:
        return False
    return numbers_in(predicted) == numbers_in(gold) and gold.split(" ")[0].upper() in predicted.upper()


def score(item: BenchItem, answer: SystemAnswer, conn) -> dict:
    row = {"item_id": item.item_id, "track": item.problem_type, "satisfiable": item.satisfiable,
           "status": answer.status, "answered": answer.status == "answered", "error": answer.status == "error",
           "correct": False, "invalid": False, "invented_id": False, "wrong_assertion": False,
           "offer_id": answer.offer_id, "label": answer.label, "amount": answer.amount, "steps": answer.steps}
    if item.problem_type == "fare":
        if not row["answered"] or answer.kind != "fare":
            row["correct"] = not item.satisfiable and not row["error"]
            row["invalid"] = row["answered"]  # answered a flight request with a policy label
            return row
        offers = {o.segment_id: o for o in snapshot_options(conn, item.context["search_ids"])}
        offer = offers.get(answer.offer_id)
        row["invented_id"] = offer is None
        valid = offer is not None and satisfies(SearchPlan.model_validate(item.plan), offer)
        row["invalid"] = not valid
        row["correct"] = valid and item.satisfiable and offer.fare_per_pax == item.gold_best_price
        row["price_reported_right"] = offer is not None and answer.price == offer.fare_per_pax
        return row
    gold = gold_label(item)
    if not row["answered"]:
        row["correct"] = gold is None and not row["error"]
        return row
    label, amount = gold if gold else (None, None)
    accepted = EQUIVALENT.get((item.context["kind"], label), {label})
    right = (answer.kind == "policy" and gold is not None and answer.label in accepted
             and (label != "amount" or _same_amount(answer.amount, amount)))
    row["correct"], row["wrong_assertion"] = right, not right
    return row


# ---- PRV as a system --------------------------------------------------------------------------------


def prv_fare_answer(item: BenchItem, conn, make_agent=None) -> SystemAnswer:
    """PRV on a fare item: rule planner + the snapshot's offers + verifier + reflector (no LLM). Pass
    `make_agent` (a `real_agent_factory`) when answering many items: building one scans the offer store."""
    from prv.agent.run import real_agent_factory

    answer = (make_agent or real_agent_factory(conn))(item).ask(item.query)
    if answer.status.value == "ok" and answer.best is not None:
        return SystemAnswer("answered", "fare", answer.best.segment_id, answer.best.fare_per_pax,
                            steps=[s.node for s in answer.trace])
    return SystemAnswer("abstain", "fare", steps=[s.node for s in answer.trace])


def prv_policy_answer(item: BenchItem, answerer) -> SystemAnswer:
    result = answerer.answer(item.query)
    if result.status == "answered":
        return SystemAnswer("answered", "policy", label=result.label, amount=result.amount,
                            steps=["retrieve", "ground"])
    return SystemAnswer("abstain", "policy", steps=["retrieve", "ground", result.reason or ""])


# ---- running and summarising ------------------------------------------------------------------------


def run_evaluation(items: Sequence[BenchItem], systems: Sequence[System], conn, out: Path) -> list[dict]:
    out.parent.mkdir(parents=True, exist_ok=True)
    done: dict[tuple[str, str], dict] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[(row["system"], row["item_id"])] = row
    rows = []
    with open(out, "a", encoding="utf-8") as handle:
        for system in systems:
            for item in items:
                key = (system.name, item.item_id)
                if key in done:
                    rows.append(done[key])
                    continue
                started = time.perf_counter()
                try:
                    answer, llm = system(item)
                except Exception as error:  # noqa: BLE001 - a failing system is scored, not fatal
                    answer = SystemAnswer("error", error=f"{type(error).__name__}: {error}"[:200])
                    llm = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
                row = {"system": system.name, **score(item, answer, conn), "llm": llm,
                       "seconds": round(time.perf_counter() - started, 3), "error_text": answer.error}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows.append(row)
    return rows


def mcnemar_p(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired outcomes (binomial on the discordant pairs)."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _ci(values: list[float], draws: int, rng: random.Random) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return means[int(0.025 * (draws - 1))], means[int(0.975 * (draws - 1))]


def summarise(rows: list[dict], bootstrap: int = 1000, baseline: str = "prv", seed: int = 0) -> list[dict]:
    table = []
    for system, track in sorted({(r["system"], r["track"]) for r in rows}):
        sel = sorted((r for r in rows if r["system"] == system and r["track"] == track), key=lambda r: r["item_id"])
        n = len(sel)
        correct = [float(r["correct"]) for r in sel]
        bad = [float(r["invalid"] or r["wrong_assertion"]) for r in sel]
        low, high = _ci(correct, bootstrap, random.Random(seed))
        bad_low, bad_high = _ci(bad, bootstrap, random.Random(seed + 1))
        declined = [r for r in sel if not r["answered"]]
        should = [r for r in sel if not r["satisfiable"]]
        reference = {r["item_id"]: r["correct"] for r in rows if r["system"] == baseline and r["track"] == track}
        paired = [r for r in sel if r["item_id"] in reference]
        table.append({
            "system": system, "track": track, "items": n,
            "correct": sum(correct) / n, "ci_low": low, "ci_high": high,
            "invalid_or_wrong": sum(bad) / n, "bad_ci_low": bad_low, "bad_ci_high": bad_high,
            "answered": sum(r["answered"] for r in sel) / n, "errors": sum(r["error"] for r in sel),
            "abstention_precision": (sum(not r["satisfiable"] for r in declined) / len(declined)) if declined else None,
            "abstention_recall": (sum(not r["answered"] for r in should) / len(should)) if should else None,
            "mean_llm_calls": sum(r["llm"]["calls"] for r in sel) / n,
            "mean_tokens": sum(r["llm"]["prompt_tokens"] + r["llm"]["completion_tokens"] for r in sel) / n,
            "mean_seconds": sum(r.get("seconds", r["llm"]["seconds"]) for r in sel) / n,
            "mcnemar_p_vs_prv": None if system == baseline or not paired else
            mcnemar_p([r["correct"] for r in paired], [reference[r["item_id"]] for r in paired]),
        })
    return table


# ---- the real systems -------------------------------------------------------------------------------


def build_systems(names: Sequence[str], conn, rules_path: Path, llm) -> list[System]:
    """PRV and the baselines over the real data, all on the same local model `llm`."""
    from prv.answer.policy import PolicyAnswerer
    from prv.baselines.common import FareSearch, RuleSearch
    from prv.baselines.plain_rag import PlainRAG
    from prv.baselines.react import ReActAgent
    from prv.rules.corpus import build_corpus, load_records
    from prv.rules.dense import CachedEmbedder, FastEmbedder
    from prv.rules.ground import GroundingChecker, OnnxNLI
    from prv.rules.retrieve import RuleRetriever

    passages = build_corpus(load_records(rules_path))
    embedder = CachedEmbedder(FastEmbedder(), rules_path.parent / "rule_vectors")
    retriever = RuleRetriever(passages, embedder)
    carriers = {c for p in passages for c in p.carriers}

    def as_of(item):
        return date.fromisoformat(item.context["as_of"]) if "as_of" in item.context else POLICY_AS_OF

    def ids(item):
        return item.context.get("search_ids", [])

    def tools(item):
        return {"search_fares": FareSearch(conn, ids(item), as_of(item)), "search_rules": RuleSearch(retriever)}

    def measured(name, run):
        def system(item):
            before = llm.stats.snapshot()
            answer = run(item)
            after = llm.stats.snapshot()
            return answer, {k: round(after[k] - before[k], 3) for k in after}

        system.name = name
        return system

    built = {}
    if "prv" in names:
        from prv.agent.run import real_agent_factory

        answerer = PolicyAnswerer(retriever, GroundingChecker(OnnxNLI()), llm, carriers)
        make_agent = real_agent_factory(conn)
        built["prv"] = measured("prv", lambda item: prv_fare_answer(item, conn, make_agent)
                                if item.problem_type == "fare" else prv_policy_answer(item, answerer))
    if "plain_rag" in names:
        rag = PlainRAG(passages, embedder, llm)
        built["plain_rag"] = measured("plain_rag", lambda item: rag.run(item.query, conn, ids(item), as_of(item)))
    if "react" in names:
        built["react"] = measured("react", lambda item: ReActAgent(llm, tools(item)).run(item.query, as_of(item)))
    if "crew" in names:
        from prv.baselines.crew import CrewSystem

        crew = CrewSystem(llm)
        built["crew"] = measured("crew", lambda item: crew.run(item.query, as_of(item), tools(item)))
    return [built[name] for name in names if name in built]


def main(argv: list[str] | None = None) -> int:
    from prv.llm.chat import CachedChat, LlamaCppChat
    from prv.tools.offer_search import open_offers

    parser = argparse.ArgumentParser(description="Compare PRV with the baselines on the real tracks")
    parser.add_argument("--systems", default="prv,plain_rag,react,crew")
    parser.add_argument("--fare", type=Path, default=Path("data/bench/real_fare.jsonl"))
    parser.add_argument("--policy", type=Path, default=Path("data/bench/real_policy.jsonl"))
    parser.add_argument("--offers", type=Path, default=Path("data/interim/offers.db"))
    parser.add_argument("--rules", type=Path, default=Path("data/interim/fare_rules.jsonl"))
    parser.add_argument("--fare-n", type=int, default=40)
    parser.add_argument("--policy-n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("artifacts/systems"))
    args = parser.parse_args(argv)
    conn = open_offers(args.offers)
    items = sample_items(read_jsonl(args.fare), read_jsonl(args.policy), args.fare_n, args.policy_n, args.seed)
    llm = CachedChat(LlamaCppChat(), args.out / "llm_cache.jsonl")
    systems = build_systems(args.systems.split(","), conn, args.rules, llm)
    rows = run_evaluation(items, systems, conn, args.out / "rows.jsonl")
    table = summarise(rows)
    (args.out / "summary.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
