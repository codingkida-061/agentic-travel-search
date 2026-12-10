"""Real fare-rule (policy) benchmark track, with gold that never comes from reading the rule text.

Gold answers come from the backend parsers' structured fields of the same trace (2026-10-22 recon):
- GDS refundability from Fare_PriceUpsell, kept only when the Fare_InformativePricing NON-REFUNDABLE flag
  agrees (non_refundable with the flag, partially_refundable without it). Keyword gold would be wrong:
  partially refundable fares also print "NON-REFUNDABLE" in some clause.
- GDS cancellation penalty from FIP penaltiesAmount; answerable from the corpus only when the amount and
  currency appear in that trace's category-16 text, else the gold is "not stated".
- NDC cancellation / change allowed from the PenaltyPolicy; NDC fee amounts never appear in the brand
  text, so fee questions are "not stated" (abstention tests), with the structured value kept.
- Change, advance-purchase and minimum/maximum-stay questions are retrieval items: the relevant rule
  category is known, the answer is read from it.
- A GDS trace whose airline returned no rule text gives "not stated" items.
- Scoot gold is read from its own remark text, so Scoot items are flagged `circular` (report apart).

Relevant documents follow the ATPCO category map (cancel/refund -> 16, 33; change -> 31, 16; advance
purchase -> 5; minimum stay -> 6; maximum stay -> 7) over the trace's own sections, merged over traces
that share the same carrier, fare basis (or NDC brand) and question. Items carry the gold in `context`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable
from pathlib import Path

from prv.bench.items import BenchItem, write_jsonl
from prv.rules.corpus import Passage, build_corpus, doc_id, load_records
from prv.rules.ground import numbers_in
from prv.schema import PlanType, SearchPlan

NOT_STATED = "not stated"

RELEVANT_CATEGORIES: dict[str, set[str]] = {
    "refundable": {"16", "33", "remark"}, "change": {"31", "16", "remark"}, "advance_purchase": {"5"},
    "min_stay": {"6"}, "max_stay": {"7"}, "penalty_amount": {"16"},
    "cancel_allowed": {"brand"}, "change_allowed": {"brand"}, "cancel_fee": {"brand"}, "change_fee": {"brand"},
}

TEMPLATES: dict[str, dict[str, str]] = {
    "refundable": {"gds": "{c} {f} REFUND RULES?", "loose": "is {c} fare {f} refundable or not",
                   "plain": "Can a {c} ticket on fare {f} be refunded?"},
    "change": {"gds": "{c} {f} DATE CHANGE RULES?", "loose": "{c} {f} date change allowed?",
               "plain": "What are the rules for changing the date on a {c} {f} ticket?"},
    "advance_purchase": {"gds": "{c} {f} ADVANCE PURCHASE RULE?", "loose": "{c} {f} advance purchase rule",
                         "plain": "What is the advance purchase rule for {c} fare {f}?"},
    "min_stay": {"gds": "{c} {f} MIN STAY RULE?", "loose": "{c} {f} minimum stay rule",
                 "plain": "Is there a minimum stay rule on {c} fare {f}?"},
    "max_stay": {"gds": "{c} {f} MAX STAY RULE?", "loose": "{c} {f} maximum stay rule",
                 "plain": "Is there a maximum stay rule on {c} fare {f}?"},
    "penalty_amount": {"gds": "{c} {f} CANX PENALTY AMOUNT?", "loose": "{c} {f} cancellation penalty how much",
                       "plain": "How much is the cancellation penalty on {c} fare {f}?"},
    "cancel_allowed": {"gds": "{c} {f} CANX ALLOWED?", "loose": "{c} {f} cancel allowed?",
                       "plain": "Can I cancel a {c} {f} ticket?"},
    "change_allowed": {"gds": "{c} {f} DATE CHANGE ALLOWED?", "loose": "{c} {f} date change ok?",
                       "plain": "Can I change the date on a {c} {f} ticket?"},
    "cancel_fee": {"gds": "{c} {f} CANX FEE BEFORE DEP?", "loose": "{c} {f} cancellation fee before departure",
                   "plain": "What is the cancellation fee before departure for {c} {f}?"},
    "change_fee": {"gds": "{c} {f} CHANGE FEE BEFORE DEP?", "loose": "{c} {f} change fee before departure",
                   "plain": "What is the change fee before departure for {c} {f}?"},
}

_KIND_CATEGORY = {"advance_purchase": "5", "min_stay": "6", "max_stay": "7", "change": "31"}


def _money(fee: dict | None) -> str | None:
    if not fee or fee.get("amount") in (None, -1, 0):
        return None
    amount = fee["amount"]
    amount = int(amount) if float(amount).is_integer() else amount
    return f"{fee.get('currency') or ''} {amount}".strip()


def _docs(record: dict, kind: str) -> list[str]:
    wanted = RELEVANT_CATEGORIES[kind]
    return [doc_id(record["source"], s["category"], s.get("title"), s["text"])
            for s in record["sections"] if s["category"] in wanted]


def _states(record: dict, amount: float, currency: str | None) -> bool:
    for section in record["sections"]:
        if section["category"] == "16" and amount in numbers_in(section["text"]) and \
                (currency is None or currency.upper() in section["text"].upper()):
            return True
    return False


def _questions(record: dict) -> Iterable[tuple[str, str | None, bool, str | None, list[str]]]:
    """(kind, answer, answerable, structured value, gold docs) for one trace."""
    facts, source = record["facts"], record["source"]
    if source == "amadeus_gds":
        if record["status"] != "ok":
            for kind in ("refundable", "change"):
                yield kind, NOT_STATED, False, None, []
            return
        refundable, flag = facts.get("upsell_refundable"), facts.get("fip_non_refundable")
        if (refundable, flag) in (("non_refundable", True), ("partially_refundable", False)):
            yield "refundable", refundable, True, None, _docs(record, "refundable")
        for kind, category in _KIND_CATEGORY.items():
            if category in facts.get("categories", []):
                yield kind, None, True, None, _docs(record, kind)
        for penalty in facts.get("penalties") or []:
            if penalty.get("qualifier") != "700":
                continue
            value = _money(penalty)
            if value and _states(record, penalty["amount"], penalty.get("currency")):
                yield "penalty_amount", value, True, value, _docs(record, "penalty_amount")
            elif value:
                yield "penalty_amount", NOT_STATED, False, value, []
            break
    elif source == "amadeus_ndc":
        if record["status"] != "ok" or facts.get("mixed_brands"):
            return
        for kind, key in (("cancel_allowed", "cancel_allowed"), ("change_allowed", "change_allowed")):
            if facts.get(key) is not None:
                yield kind, "allowed" if facts[key] else "not allowed", True, None, _docs(record, kind)
        for kind, key in (("cancel_fee", "cancel_fees"), ("change_fee", "change_fees")):
            value = _money((facts.get(key) or {}).get("before"))
            if value:
                yield kind, NOT_STATED, False, value, []
    elif source == "scoot" and record["status"] == "ok":
        if facts.get("refundable") is not None:
            yield ("refundable", "non_refundable" if not facts["refundable"] else "refundable", True, None,
                   _docs(record, "refundable"))


def policy_items(records: list[dict], passages: list[Passage], seed: int = 29,
                 styles: tuple[str, ...] = ("gds", "loose", "plain")) -> list[BenchItem]:
    known = {p.doc_id for p in passages}
    merged: dict[tuple, dict] = {}
    for record in records:
        carrier = record.get("carrier")
        if not carrier:
            continue
        brand = record.get("fare_family") if record["source"] != "amadeus_gds" else None
        fare_basis = record.get("fare_basis") if record["source"] == "amadeus_gds" else None
        for kind, answer, answerable, structured, docs in _questions(record):
            key = (kind, carrier, fare_basis, brand)
            entry = merged.setdefault(key, {"kind": kind, "carrier": carrier, "fare_basis": fare_basis,
                                            "brand": brand, "source": record["source"], "answer": answer,
                                            "answerable": answerable, "structured_value": structured,
                                            "gold_docs": set(), "trace_ids": set(),
                                            "circular": bool(record["facts"].get("circular"))})
            if (entry["answer"], entry["structured_value"]) != (answer, structured):
                entry["conflict"] = True  # traces disagree on the gold or its structured value: drop the item
            entry["gold_docs"].update(d for d in docs if d in known)
            entry["trace_ids"].add(record["trace_id"])
    rng = random.Random(seed)
    items = []
    for key in sorted(merged, key=lambda k: tuple(str(x) for x in k)):
        entry = merged[key]
        if entry.get("conflict") or (entry["answerable"] and not entry["gold_docs"]):
            continue
        style = rng.choice(styles)
        query = TEMPLATES[entry["kind"]][style].format(c=entry["carrier"], f=entry["fare_basis"] or entry["brand"])
        context = {"track": "real", **{k: v for k, v in entry.items() if k not in ("gold_docs", "trace_ids")},
                   "gold_docs": sorted(entry["gold_docs"]), "trace_ids": sorted(entry["trace_ids"])}
        context.pop("answerable")
        items.append(BenchItem(
            item_id=f"real-policy-{seed}-{len(items):05d}", problem_type="policy", style=style, template=style,
            query=query, plan=SearchPlan(type=PlanType.POLICY, question=query).model_dump(mode="json"),
            satisfiable=entry["answerable"], context=context,
        ))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the real fare-rule (policy) benchmark track")
    parser.add_argument("--rules", type=Path, default=Path("data/interim/fare_rules.jsonl"))
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--out", type=Path, default=Path("data/bench/real_policy.jsonl"))
    args = parser.parse_args()
    records = load_records(args.rules)
    items = policy_items(records, build_corpus(records), args.seed)
    write_jsonl(items, args.out)
    summary: dict = {"items": len(items), "answerable": sum(i.satisfiable for i in items)}
    for item in items:
        summary.setdefault("by_kind", {}).setdefault(item.context["kind"], 0)
        summary["by_kind"][item.context["kind"]] += 1
    summary["circular"] = sum(i.context["circular"] for i in items)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
