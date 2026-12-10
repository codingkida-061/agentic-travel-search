"""The Plan-Retrieve-Verify pipeline as a LangGraph state graph.

    plan ──(unreadable)──────────────────────────────────────────────► answer
      └─► route ──(policy / personalised: not supported yet)─────────► answer
            ├─(fare)─► fare_search ─► verify ──(found)───────────────► answer
            │               ▲           └─(nothing valid)─► reflect ──(ladder exhausted)─► answer
            │               └───────(rung needs a new search)─┘  │
            │                           ▲───(re-verify / split)──┘
            └─(calendar: flex >= 3 and a strategy)─► probe ─────────► answer

Every node appends a TraceStep, so any answer can be explained step by step. A composite plan from
the rule planner (a group of 10 or more) runs its first fare step; the split rung handles groups.
"""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from prv.agent.tools import FareTool
from prv.answer.compare import compare
from prv.answer.compose import (
    Answer,
    CalendarDay,
    CalendarResult,
    TraceStep,
    compose_abstain,
    compose_calendar,
    compose_clarify,
    compose_found,
    compose_policy,
    compose_split,
    compose_unsupported,
)
from prv.calendar.calendars import Calendar
from prv.calendar.probing import probe
from prv.planners.rule_based import PlanningError
from prv.reflect.ladder import MAX_SEARCH_RELAXATIONS, Relaxation, SplitLeg, ladder, split_party
from prv.schema import FlightOption, PlanType, SearchPlan
from prv.verify.constraints import best_option, valid_options

CALENDAR_MIN_FLEX = 3


class AgentState(TypedDict, total=False):
    query: str
    plan: SearchPlan | None          # as read from the query
    error: str | None
    route: str                       # fare | calendar | policy | unsupported
    active: SearchPlan               # the plan being searched and verified
    candidates: list[FlightOption]
    first_candidates: list[FlightOption]
    valid: list[FlightOption]
    best: FlightOption | None
    rungs: list[Relaxation]
    relaxation: Relaxation | None
    tried: list[str]
    searches: int                    # relaxation searches used
    next: str                        # reflect's decision: search | verify | split | give_up
    split: list[SplitLeg] | None
    calendar: CalendarResult | None
    probed: list[FlightOption]
    trace: list[TraceStep]
    carrier: str | None              # policy: the airline read from the question
    passages: list                   # policy: the retrieved rule passages
    policy_result: Any               # policy: the answerer's PolicyResult
    answer: Answer


def _traced(state: AgentState, node: str, summary: str, started: float, **update: Any) -> dict:
    attempt = len(state.get("tried", [])) + (1 if state.get("relaxation") else 0)
    step = TraceStep(node=node, attempt=attempt, summary=summary, ms=round((time.perf_counter() - started) * 1000, 3))
    return {**update, "trace": [*state.get("trace", []), step]}


class PRVAgent:
    def __init__(self, planner, tool: FareTool, nearby: dict[str, list[str]], strategy=None,
                 probe_budget: int | None = None, calendar_history: list[Calendar] | None = None,
                 policy=None) -> None:
        self.planner = planner
        self.policy = policy  # a prv.answer.policy.PolicyAnswerer; without one, policy is not supported
        self.tool = tool
        self.nearby = nearby
        self.strategy = strategy
        self.probe_budget = probe_budget
        self.calendar_history = calendar_history or []
        self.graph = self._build()

    # ---- nodes ---------------------------------------------------------------------------------

    def _plan(self, state: AgentState) -> dict:
        started = time.perf_counter()
        try:
            plan = self.planner.plan(state["query"])
        except PlanningError as error:
            return _traced(state, "plan", f"could not read the query: {error}", started, plan=None,
                           error=str(error))
        return _traced(state, "plan", f"{plan.type.value} plan", started, plan=plan, error=None)

    def _route(self, state: AgentState) -> dict:
        started = time.perf_counter()
        plan = state["plan"]
        if plan.type is PlanType.COMPOSITE:
            plan = plan.steps[0]
        if plan.type is PlanType.POLICY and self.policy is not None:
            return _traced(state, "route", "policy via fare-rule retrieval", started, route="policy")
        if plan.type is not PlanType.FARE:
            return _traced(state, "route", f"{plan.type.value}: not supported yet", started, route="unsupported")
        route = ("calendar" if self.strategy is not None and plan.date_flex_days >= CALENDAR_MIN_FLEX
                 else "fare")
        return _traced(state, "route", f"{route} via {self.tool.name}", started, route=route, active=plan,
                       rungs=ladder(plan, self.nearby), tried=[], searches=0, relaxation=None)

    def _fare_search(self, state: AgentState) -> dict:
        started = time.perf_counter()
        candidates = self.tool.search(state["active"])
        update = {"candidates": candidates}
        if "first_candidates" not in state:
            update["first_candidates"] = candidates
        return _traced(state, "fare_search", f"{len(candidates)} candidates", started, **update)

    def _verify(self, state: AgentState) -> dict:
        started = time.perf_counter()
        valid = valid_options(state["active"], state["candidates"])
        best = best_option(state["active"], state["candidates"])
        return _traced(state, "verify", f"{len(valid)} of {len(state['candidates'])} satisfy the plan", started,
                       valid=valid, best=best)

    def _reflect(self, state: AgentState) -> dict:
        started = time.perf_counter()
        tried = list(state["tried"])
        if state.get("relaxation") is not None:
            tried.append(state["relaxation"].description)  # it was verified and found nothing
        rungs = list(state["rungs"])
        searches = state["searches"]
        plan = self._asked(state)  # every rung starts from the plan as asked
        while rungs:
            rung = rungs.pop(0)
            if rung.needs_search:
                if searches >= MAX_SEARCH_RELAXATIONS:
                    continue
                return _traced(state, "reflect", f"try {rung.description}", started, rungs=rungs, tried=tried,
                               relaxation=rung, active=rung.plan, searches=searches + 1, next="search")
            if rung.name == "split":
                legs = split_party(plan, state["first_candidates"])
                if legs:
                    return _traced(state, "reflect", f"split across {len(legs)} flights", started, rungs=rungs,
                                   tried=tried, relaxation=rung, split=legs, next="split")
                tried.append(rung.description)
                continue
            return _traced(state, "reflect", f"try {rung.description}", started, rungs=rungs, tried=tried,
                           relaxation=rung, active=rung.plan, candidates=state["first_candidates"], next="verify")
        return _traced(state, "reflect", "nothing left to relax", started, rungs=[], tried=tried, relaxation=None,
                       next="give_up")

    def _probe(self, state: AgentState) -> dict:
        started = time.perf_counter()
        plan = state["active"]
        flex = plan.date_flex_days
        dates = [plan.date + timedelta(days=k) for k in range(-flex, flex + 1)]
        found: dict[int, list[FlightOption]] = {}

        def price_of(k: int) -> int | None:
            day_plan = plan.model_copy(update={"date": dates[k], "date_flex_days": 0})
            found[k] = self.tool.search(day_plan)
            best = best_option(day_plan, found[k])
            return best.fare_per_pax if best else None

        budget = self.probe_budget if self.probe_budget is not None else len(dates)
        order, observed = probe(dates, price_of, self.strategy, budget, self.calendar_history)
        probed = [option for k in order for option in found[k]]
        valid = valid_options(plan, probed)
        best = best_option(plan, probed)
        calendar = CalendarResult(
            days=[CalendarDay(date=d, probed=k in observed, price=observed.get(k)) for k, d in enumerate(dates)],
            best_date=best.flight_date.isoformat() if best else None, probes_used=len(order),
            probe_budget=budget, strategy=self.strategy.name)
        return _traced(state, "probe", f"{len(order)} of {len(dates)} days ({self.strategy.name})", started,
                       probed=probed, valid=valid, best=best, calendar=calendar)

    def _retrieve(self, state: AgentState) -> dict:
        started = time.perf_counter()
        carrier, passages = self.policy.retrieve(state["query"])
        return _traced(state, "retrieve", f"{len(passages)} rule passages" + (f" for {carrier}" if carrier else ""),
                       started, carrier=carrier, passages=passages)

    def _ground(self, state: AgentState) -> dict:
        started = time.perf_counter()
        result = self.policy.answer_from(state["query"], state["carrier"], state["passages"])
        summary = "grounded" if result.status == "answered" else f"abstain: {result.reason}"
        return _traced(state, "ground", summary, started, policy_result=result)

    def _answer(self, state: AgentState) -> dict:
        started = time.perf_counter()
        query, trace = state["query"], state.get("trace", [])
        plan = state.get("plan")
        if plan is None:
            answer = compose_clarify(query, trace)
        elif state.get("route") == "unsupported":
            answer = compose_unsupported(query, plan, trace)
        elif state.get("route") == "policy":
            answer = compose_policy(query, plan, state["policy_result"], trace)
        elif state.get("route") == "calendar":
            answer = compose_calendar(query, state["active"], state["best"], state["valid"], state["probed"],
                                      state["calendar"], trace, compare(state["valid"]))
        elif state.get("next") == "split":
            answer = compose_split(query, self._asked(state), state["split"], state["relaxation"], trace)
        elif state.get("best") is not None:
            answer = compose_found(query, self._asked(state), state["active"], state["best"], state["valid"],
                                   state["candidates"], state.get("relaxation"), trace, compare(state["valid"]))
        else:
            answer = compose_abstain(query, self._asked(state), state["first_candidates"], state["tried"], trace)
        step = TraceStep(node="answer", attempt=0, summary=answer.status.value,
                         ms=round((time.perf_counter() - started) * 1000, 3))
        answer = answer.model_copy(update={"trace": [*trace, step]})
        return {"answer": answer}

    @staticmethod
    def _asked(state: AgentState) -> SearchPlan:
        plan = state["plan"]
        return plan.steps[0] if plan.type is PlanType.COMPOSITE else plan

    # ---- graph ---------------------------------------------------------------------------------

    def _build(self):
        graph = StateGraph(AgentState)
        for name, node in (("plan", self._plan), ("route", self._route), ("fare_search", self._fare_search),
                           ("verify", self._verify), ("reflect", self._reflect), ("probe", self._probe),
                           ("retrieve", self._retrieve), ("ground", self._ground), ("answer", self._answer)):
            graph.add_node(name, node)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", lambda s: "answer" if s.get("plan") is None else "route",
                                    ["answer", "route"])
        graph.add_conditional_edges("route", lambda s: {"fare": "fare_search", "calendar": "probe",
                                                        "policy": "retrieve"}.get(s["route"], "answer"),
                                    ["fare_search", "probe", "retrieve", "answer"])
        graph.add_edge("retrieve", "ground")
        graph.add_edge("ground", "answer")
        graph.add_edge("fare_search", "verify")
        graph.add_conditional_edges("verify", lambda s: "answer" if s.get("best") is not None else "reflect",
                                    ["answer", "reflect"])
        graph.add_conditional_edges("reflect", lambda s: {"search": "fare_search", "verify": "verify"}.get(
            s["next"], "answer"), ["fare_search", "verify", "answer"])
        graph.add_edge("probe", "answer")
        graph.add_edge("answer", END)
        return graph.compile()

    def ask(self, query: str) -> Answer:
        return self.graph.invoke({"query": query, "trace": []})["answer"]


def mermaid(agent: PRVAgent) -> str:
    """The graph as Mermaid text, for the thesis figure."""
    return agent.graph.get_graph().draw_mermaid()


class _NoTool:
    name = "none"

    def search(self, plan: SearchPlan) -> list[FlightOption]:
        raise RuntimeError("drawing only")


def main(argv: list[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Write the pipeline graph as Mermaid text")
    parser.add_argument("--out", type=Path, default=Path("docs/figures/prv_graph.mmd"))
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(mermaid(PRVAgent(None, _NoTool(), nearby={})), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
