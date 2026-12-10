"""Policy answerer: answer a fare-rule question from retrieved rules, or abstain.

    retrieve (BM25 + carrier filter, the best retriever in Phase 3, filled up from the dense ranking)
    -> the LLM picks a label from a closed set and quotes the sentence it relies on (JSON, schema-constrained)
    -> the quote must really be in a retrieved passage (fuzzy match >= QUOTE_MATCH)
    -> the claim the label makes must pass the grounding check (NLI entailment and every number present)
    -> otherwise abstain, saying why

The answer text is a template around the label and the verbatim quote, so the LLM never writes free
text the user reads.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from prv.llm.chat import ChatModel, parse_json
from prv.rules.corpus import Passage
from prv.rules.ground import Grounding, GroundingChecker
from prv.rules.retrieve import RuleRetriever, top_passages

LABELS = ("non_refundable", "partially_refundable", "refundable", "allowed", "not_allowed", "amount", "not_stated")
QUOTE_MATCH = 90
TOP_K = 4  # passages, not documents: the sentence to quote may sit in any chunk
QUOTE_CHARS = 300  # the model copies whole GDS blocks; a capped quote still matches as a substring
REPLY_TOKENS = 256  # the longest capped reply over the real passages is 204 tokens, so every reply closes

SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)},
                   "amount": {"anyOf": [{"type": "string", "maxLength": 40}, {"type": "null"}]},
                   "quote": {"type": "string", "maxLength": QUOTE_CHARS}},
    "required": ["label", "amount", "quote"],
}

SYSTEM = (
    "You answer airline fare-rule questions using ONLY the numbered rule passages given. Reply with JSON "
    '{"label": ..., "amount": ..., "quote": ...}. label is one of: non_refundable (no refund at all), '
    "partially_refundable (refund with a charge), refundable (refund free of charge), allowed or not_allowed "
    "(for questions whether cancelling or changing is possible), amount (for questions asking how much; put "
    "the amount with its currency in amount), not_stated (the passages do not answer the question). quote is "
    "one sentence copied exactly from the passages that supports the answer; empty when not_stated."
)

_PHRASES = {"non_refundable": "The ticket is non-refundable", "partially_refundable":
            "The ticket can be refunded for a charge", "refundable": "The ticket can be refunded free of charge"}


def detect_carrier(question: str, carriers: Collection[str]) -> str | None:
    """The first two-character airline code in the question that the corpus knows."""
    for token in re.findall(r"\b[A-Z0-9]{2}\b", question.upper()):
        if token in carriers:
            return token
    return None


def _squash(text: str) -> str:
    """Upper case, every run of whitespace one space: GDS rule text is laid out in indented columns."""
    return " ".join(text.split()).upper()


def _is_change(question: str) -> bool:
    return re.search(r"\b(change|changes|changing|date|reissue|rebook)\b", question, re.IGNORECASE) is not None


def claim_for(label: str, amount: str | None, question: str) -> str | None:
    change = _is_change(question)
    if label in _PHRASES:
        return _PHRASES[label] + "."
    if label == "allowed":
        return "The date can be changed." if change else "The ticket can be cancelled."
    if label == "not_allowed":
        return "The date cannot be changed." if change else "The ticket cannot be cancelled."
    if label == "amount" and amount:
        return f"The {'change' if change else 'cancellation'} charge is {amount}."
    return None


@dataclass
class PolicyResult:
    status: str                         # answered | abstain
    question: str
    carrier: str | None
    passages: list[Passage] = field(default_factory=list)
    label: str | None = None
    amount: str | None = None
    quote: str | None = None
    grounding: Grounding | None = None
    text: str = ""
    reason: str | None = None           # why it abstained


class PolicyAnswerer:
    def __init__(self, retriever: RuleRetriever, checker: GroundingChecker, llm: ChatModel,
                 carriers: Collection[str], k: int = TOP_K) -> None:
        self.retriever, self.checker, self.llm = retriever, checker, llm
        self.carriers, self.k = set(carriers), k

    def _prompt(self, question: str, passages: list[Passage]) -> list[dict]:
        numbered = "\n\n".join(f"[{n}] ({p.title})\n{p.text}" for n, p in enumerate(passages, start=1))
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Rule passages:\n{numbered}\n\nQuestion: {question}"}]

    def _abstain(self, result: PolicyResult, reason: str) -> PolicyResult:
        result.status, result.reason = "abstain", reason
        result.text = f"I cannot answer this from the fare rules: {reason}."
        return result

    def retrieve(self, question: str) -> tuple[str | None, list[Passage]]:
        carrier = detect_carrier(question, self.carriers)
        return carrier, [h.passage for h in top_passages(self.retriever, question, self.k, carrier)]

    def answer(self, question: str) -> PolicyResult:
        carrier, passages = self.retrieve(question)
        return self.answer_from(question, carrier, passages)

    def answer_from(self, question: str, carrier: str | None, passages: list[Passage]) -> PolicyResult:
        """Ask the model about the retrieved passages, then check the quote and ground the claim."""
        result = PolicyResult(status="abstain", question=question, carrier=carrier, passages=list(passages))
        if not passages:
            return self._abstain(result, "no rule found")
        reply = parse_json(self.llm.chat(self._prompt(question, result.passages), max_tokens=REPLY_TOKENS,
                                         json_schema=SCHEMA))
        if not reply or reply.get("label") not in LABELS:
            return self._abstain(result, "unreadable model reply")
        result.label, result.amount = reply["label"], reply.get("amount")
        result.quote = (reply.get("quote") or "").strip()
        if result.label == "not_stated":
            return self._abstain(result, "the rules found do not say")
        quoted = [p for p in result.passages
                  if result.quote and fuzz.partial_ratio(_squash(result.quote), _squash(p.text)) >= QUOTE_MATCH]
        if not quoted:
            return self._abstain(result, "the quote is not in the rules")
        claim = claim_for(result.label, result.amount, question)
        result.grounding = self.checker.check(claim, result.passages) if claim else None
        if result.grounding is None or not result.grounding.grounded:
            return self._abstain(result, "the claim is not supported by the rules")
        result.status = "answered"
        result.text = f"{claim} The rule says: “{result.quote}” [rule:{result.grounding.passage_id}]"
        return result

    def to_json(self, result: PolicyResult) -> str:
        return json.dumps({"status": result.status, "label": result.label, "amount": result.amount,
                           "reason": result.reason, "passages": [p.passage_id for p in result.passages]})
