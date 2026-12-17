"""LLM planner: a chat model reads a shorthand request and writes a SearchPlan as compact JSON.

One class serves the fine-tuned planners (no examples in the prompt) and the prompted baselines (a few
fixed examples). SYSTEM_PROMPT is what the fine-tuned models are trained on: editing it means retraining.
Decoding is left unconstrained, because the valid-JSON rate is one of the planner metrics (RQ3).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from prv.llm.chat import ChatModel
from prv.planners.plan_json import from_output, to_target
from prv.schema import SearchPlan

MAX_PLAN_TOKENS = 200

SYSTEM_PROMPT = (
    "You turn a travel agent's request into a search plan. Reply with one JSON object and nothing else.\n"
    'Keys: type ("fare", "policy", "personalised" or "composite"); origin and dest (3-letter IATA airport '
    "codes); date (YYYY-MM-DD; a date without a year is the next one on or after today); date_flex_days "
    "(0-7); pax {adt, chd, inf}; max_price_per_pax (rupees per person); baggage_kg; airline (2-character "
    'code); sort ("price", or "departure" for the earliest flight); agency_id; steps.\n'
    "Leave out every key the request does not set. A question about fare rules is a policy plan. A flight "
    "request that also asks about its fare rules is a composite plan with two steps: the fare plan, then a "
    "policy plan. A party of 10 or more seats, or a request for alternatives (split, if sold out, otherwise), "
    "is a composite plan whose only step is the fare plan. An agency code such as AG12345 makes a "
    "personalised plan."
)

Example = tuple[str, date, SearchPlan]  # (query, today, plan)


def _request(query: str, today: date) -> str:
    return f"Today: {today.isoformat()}\nRequest: {query}"


def planner_messages(query: str, today: date, examples: Sequence[Example] = ()) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_query, example_today, plan in examples:
        messages.append({"role": "user", "content": _request(example_query, example_today)})
        messages.append({"role": "assistant", "content": to_target(plan)})
    messages.append({"role": "user", "content": _request(query, today)})
    return messages


class LLMPlanner:
    """Same contract as RuleBasedPlanner: `.plan(query)` returns a SearchPlan or raises PlanningError."""

    def __init__(self, chat: ChatModel, today: date, examples: Sequence[Example] = ()) -> None:
        self.chat = chat
        self.today = today
        self.examples = list(examples)

    def plan(self, query: str) -> SearchPlan:
        reply = self.chat.chat(planner_messages(query, self.today, self.examples), max_tokens=MAX_PLAN_TOKENS)
        return from_output(reply, query)
