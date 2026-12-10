"""S2 coordinator-worker-delegator crew (design 7.1; *Building Agentic AI Systems*, Ch. 6) with CrewAI.

A hierarchical crew: the coordinator (CrewAI's manager) reads the request and delegates to a fare
researcher (search_fares) or a fare-rules researcher (search_rules), then writes the final answer. All
three run on the same local model as every other system, through `LocalLLM`. No verifier.

CrewAI sends usage telemetry by default. Every opt-out it reads is set below, before CrewAI is imported,
so nothing about a request ever leaves the machine (a test runs a crew with networking blocked).
"""

from __future__ import annotations

import os

for _flag in ("OTEL_SDK_DISABLED", "CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING"):
    os.environ[_flag] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from datetime import date
from typing import Any

from crewai import Agent, BaseLLM, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from prv.baselines.common import FINAL_INSTRUCTIONS, SystemAnswer, final_answer
from prv.llm.chat import ChatModel

MAX_ITER = 3


class LocalLLM(BaseLLM):
    """CrewAI's LLM interface over the local chat model."""

    chat_model: Any = Field(default=None, exclude=True)

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
             from_agent=None, response_model=None) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        clean = [{"role": m.get("role", "user"), "content": str(m.get("content") or "")} for m in messages]
        return self.chat_model.chat(clean, max_tokens=300, stop=list(self.stop_sequences or []) or None)  # CrewAI sets stop words per call

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return 8192


class _FareArgs(BaseModel):
    origin: str = Field(description="IATA airport code the flight leaves from")
    dest: str = Field(description="IATA airport code the flight goes to")
    date: str = Field(description="travel date, YYYY-MM-DD or '12 Oct'")
    flex_days: int = Field(default=0, description="days either side of the date")


class _RuleArgs(BaseModel):
    query: str = Field(description="the fare-rule question")
    carrier: str | None = Field(default=None, description="two-letter airline code")


class _Tool(BaseTool):
    func: Any = Field(default=None, exclude=True)

    def _run(self, **kwargs: Any) -> str:
        return self.func(**kwargs)


class CrewSystem:
    name = "crew"

    def __init__(self, llm: ChatModel) -> None:
        self.llm = LocalLLM(model=f"local/{llm.name}", chat_model=llm, temperature=0.0)

    def run(self, query: str, as_of: date, tools: dict[str, Any]) -> SystemAnswer:
        fare_tool = _Tool(name="search_fares", description=tools["search_fares"].description,
                          args_schema=_FareArgs, func=tools["search_fares"])
        rule_tool = _Tool(name="search_rules", description=tools["search_rules"].description,
                          args_schema=_RuleArgs, func=tools["search_rules"])
        fares = Agent(role="Fare researcher", goal="Find flight offers that match a travel agent's request",
                      backstory="You search the supplier offers for a route and date.", tools=[fare_tool],
                      llm=self.llm, allow_delegation=False, max_iter=MAX_ITER, verbose=False)
        rules = Agent(role="Fare-rules researcher", goal="Find what the airline fare rules say",
                      backstory="You search airline fare rules: refunds, changes, penalties.", tools=[rule_tool],
                      llm=self.llm, allow_delegation=False, max_iter=MAX_ITER, verbose=False)
        task = Task(description=f"Today is {as_of.isoformat()}. A travel agent asks: {query}\n"
                                "Delegate the search to the right researcher, then answer.",
                    expected_output=FINAL_INSTRUCTIONS)
        crew = Crew(agents=[fares, rules], tasks=[task], process=Process.hierarchical, manager_llm=self.llm,
                    memory=False, verbose=False)
        try:
            result = crew.kickoff()
        except Exception as error:  # noqa: BLE001 - a failed crew is a scored error, not a crash
            return SystemAnswer(status="error", error=f"crew failed: {type(error).__name__}")
        answer = final_answer(getattr(result, "raw", str(result)))
        answer.steps = [f"{fare_tool.name} x{tools['search_fares'].calls}",
                        f"{rule_tool.name} x{tools['search_rules'].calls}", "final"]
        return answer
