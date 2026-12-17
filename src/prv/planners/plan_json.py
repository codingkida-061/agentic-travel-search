"""The compact plan JSON an LLM planner writes, and its strict reader.

The model writes only the keys that differ from their defaults, in SearchPlan field order, and never the
policy `question`: the reader fills that with the query itself, as the rule-based planner does. Fewer
tokens to learn and generate, and no copying errors.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from prv.llm.chat import parse_json
from prv.planners.rule_based import PlanningError
from prv.schema import PlanType, SearchPlan

_NO_QUESTION = {"question": True, "steps": {"__all__": {"question"}}}


def to_target(plan: SearchPlan) -> str:
    """The reply a trained planner should give for `plan`."""
    data = plan.model_dump(mode="json", exclude_defaults=True, exclude=_NO_QUESTION)
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def _fill_question(data: dict, question: str) -> None:
    if data.get("type") == PlanType.POLICY.value:
        data["question"] = question
    steps = data.get("steps")
    if isinstance(steps, list):  # anything else is left for the schema to reject
        for step in steps:
            if isinstance(step, dict):
                _fill_question(step, question)


def from_output(text: str, query: str) -> SearchPlan:
    """The plan in a model reply. Raises PlanningError when there is no valid plan in it."""
    data = parse_json(text)
    if data is None:
        raise PlanningError(f"no JSON object in the planner reply: {text[:80]!r}")
    _fill_question(data, query.strip())
    try:
        return SearchPlan.model_validate(data)
    except ValidationError as error:
        raise PlanningError(f"invalid plan: {error.errors()[0]['msg']}") from error
