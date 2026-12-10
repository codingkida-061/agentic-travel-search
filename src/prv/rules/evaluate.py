"""Evaluate fare-rule retrieval and the grounding check on the real policy track.

Retrieval: for every item with gold documents, Recall@k, Hit@k and MRR at document level, for BM25,
dense and hybrid, with and without the carrier filter (the gold carrier: an oracle filter, the upper
bound of what a planner that reads the airline can give). 95% bootstrap interval of MRR over items.

Grounding: claims built from the gold, checked against the gold documents' passages:
    true       the gold answer as a sentence                       -> should be grounded
    negated    its opposite (or another amount)                    -> should not be grounded
    wrong_doc  the true claim against documents of an item with a different answer -> should not be
Precision and recall of "grounded", overall and per pair type and kind.

    uv run python -m prv.rules.evaluate --rules data/interim/fare_rules.jsonl \\
        --bench data/bench/real_policy.jsonl --out artifacts/rules
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from prv.bench.items import BenchItem, read_jsonl
from prv.rules.corpus import Passage, build_corpus, load_records
from prv.rules.ground import GroundingChecker
from prv.rules.retrieve import MODES, RuleRetriever

KS = (1, 5, 10)

_CLAIMS = {
    ("refundable", "non_refundable"): ("The ticket is non-refundable.", "The ticket is fully refundable."),
    ("refundable", "partially_refundable"): ("The ticket can be refunded for a charge.",
                                             "Refunds are not permitted."),
    ("cancel_allowed", "allowed"): ("The ticket can be cancelled.", "The ticket cannot be cancelled."),
    ("cancel_allowed", "not allowed"): ("The ticket cannot be cancelled.", "The ticket can be cancelled."),
    ("change_allowed", "allowed"): ("The date can be changed.", "The date cannot be changed."),
    ("change_allowed", "not allowed"): ("The date cannot be changed.", "The date can be changed."),
}


def ranking_metrics(ranked: list[str], gold: set[str], ks=KS) -> dict[str, float]:
    out = {}
    for k in ks:
        found = len(gold & set(ranked[:k]))
        out[f"recall@{k}"] = found / len(gold)
        out[f"hit@{k}"] = float(found > 0)
    first = next((rank for rank, doc in enumerate(ranked, start=1) if doc in gold), None)
    out["mrr"] = 1.0 / first if first else 0.0
    return dict(sorted(out.items(), key=lambda kv: (kv[0].split("@")[0] != "recall", kv[0])))


def _bootstrap(values: list[float], draws: int, rng: random.Random) -> tuple[float, float]:
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return means[int(0.025 * (draws - 1))], means[int(0.975 * (draws - 1))]


def evaluate_retrieval(items: list[BenchItem], retriever: RuleRetriever, ks=KS, bootstrap: int = 1000,
                       seed: int = 0) -> list[dict]:
    scored = [i for i in items if i.context["gold_docs"]]
    rows = []
    for mode in MODES:
        for use_filter in (False, True):
            per_item = []
            for item in scored:
                carrier = item.context["carrier"] if use_filter else None
                ranked = [hit.doc_id for hit in retriever.search(item.query, k=max(ks), mode=mode, carrier=carrier)]
                per_item.append(ranking_metrics(ranked, set(item.context["gold_docs"]), ks))
            mean = {key: sum(m[key] for m in per_item) / len(per_item) for key in per_item[0]} if per_item else {}
            low, high = _bootstrap([m["mrr"] for m in per_item], bootstrap, random.Random(seed)) if per_item \
                else (float("nan"), float("nan"))
            rows.append({"mode": mode, "carrier_filter": use_filter, "items": len(per_item), **mean,
                         "ci_low": low, "ci_high": high})
    return rows


def _claim(item: BenchItem) -> tuple[str, str] | None:
    kind, answer = item.context["kind"], item.context["answer"]
    if (kind, answer) in _CLAIMS:
        return _CLAIMS[(kind, answer)]
    if kind == "penalty_amount" and item.satisfiable:
        currency, amount = answer.rsplit(" ", 1)
        doubled = int(float(amount) * 2)
        return f"The cancellation charge is {answer}.", f"The cancellation charge is {currency} {doubled}."
    return None


def claim_pairs(items: list[BenchItem], passages: list[Passage]) -> list[dict]:
    by_doc: dict[str, list[Passage]] = defaultdict(list)
    for passage in passages:
        by_doc[passage.doc_id].append(passage)
    usable = [i for i in items if i.satisfiable and i.context["gold_docs"] and _claim(i)]
    pairs = []
    for item in usable:
        true, negated = _claim(item)
        premise = [p for doc in item.context["gold_docs"] for p in by_doc[doc]]
        base = {"item_id": item.item_id, "kind": item.context["kind"], "carrier": item.context["carrier"],
                "circular": item.context["circular"]}
        pairs.append({**base, "pair": "true", "claim": true, "passages": premise, "label": True})
        pairs.append({**base, "pair": "negated", "claim": negated, "passages": premise, "label": False})
        other = next((o for o in usable if o.context["kind"] == item.context["kind"]
                      and o.context["answer"] != item.context["answer"]
                      and not set(o.context["gold_docs"]) & set(item.context["gold_docs"])), None)
        if other is not None:
            wrong = [p for doc in other.context["gold_docs"] for p in by_doc[doc]]
            pairs.append({**base, "pair": "wrong_doc", "claim": true, "passages": wrong, "label": False})
    return pairs


def evaluate_grounding(pairs: list[dict], checker: GroundingChecker) -> dict:
    outcomes = []
    for pair in pairs:
        result = checker.check(pair["claim"], pair["passages"])
        outcomes.append((pair, result.grounded))
    tp = sum(1 for p, g in outcomes if g and p["label"])
    fp = sum(1 for p, g in outcomes if g and not p["label"])
    positives = sum(1 for p, _ in outcomes if p["label"])

    def rate(rows):
        return {"n": len(rows), "grounded_rate": sum(g for _, g in rows) / len(rows) if rows else None}

    by_pair = {name: rate([(p, g) for p, g in outcomes if p["pair"] == name]) for name in ("true", "negated", "wrong_doc")}
    by_kind = {}
    for kind in sorted({p["kind"] for p in pairs}):
        rows = [(p, g) for p, g in outcomes if p["kind"] == kind]
        by_kind[kind] = {"n": len(rows), "accuracy": sum(g == p["label"] for p, g in rows) / len(rows)}
    return {"pairs": len(outcomes), "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / positives if positives else None,
            "accuracy": sum(g == p["label"] for p, g in outcomes) / len(outcomes) if outcomes else None,
            "by_pair": by_pair, "by_kind": by_kind}


def main(argv: list[str] | None = None) -> int:
    from prv.rules.dense import FastEmbedder
    from prv.rules.ground import OnnxNLI

    parser = argparse.ArgumentParser(description="Evaluate fare-rule retrieval and the grounding check")
    parser.add_argument("--rules", type=Path, default=Path("data/interim/fare_rules.jsonl"))
    parser.add_argument("--bench", type=Path, default=Path("data/bench/real_policy.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/rules"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    passages = build_corpus(load_records(args.rules))
    items = read_jsonl(args.bench)
    retrieval = evaluate_retrieval(items, RuleRetriever(passages, FastEmbedder()), bootstrap=args.bootstrap)
    pairs = claim_pairs(items, passages)
    grounding = evaluate_grounding(pairs, GroundingChecker(OnnxNLI()))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "retrieval.json").write_text(json.dumps(retrieval, indent=2) + "\n", encoding="utf-8")
    (args.out / "grounding.json").write_text(json.dumps(grounding, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"corpus_passages": len(passages), "corpus_docs": len({p.doc_id for p in passages}),
                      "retrieval": retrieval, "grounding": grounding}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
