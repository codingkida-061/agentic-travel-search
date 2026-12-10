"""S1 ReAct agent (design 7.1): one LangGraph agent with PRV's tools and no verifier.

Each turn the LLM replies with JSON: a tool call {"action": "search_fares" | "search_rules", "args": {...}}
or the final answer {"action": "final", "answer": {...}}. Tool results come back as "Observation:" turns.
After MAX_STEPS tool turns the agent must answer. Whatever offer or label the model names is the answer:
nothing checks it against the request.
"""

from __future__ import annotations

from datetime import date
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from prv.baselines.common import FINAL_INSTRUCTIONS, FINAL_SCHEMA, SystemAnswer, final_answer
from prv.llm.chat import ChatModel, parse_json

MAX_STEPS = 4

ACTION_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["search_fares", "search_rules", "final"]},
                   "args": {"type": "object"}, "answer": {"anyOf": [FINAL_SCHEMA, {"type": "null"}]}},
    "required": ["action"],
}


class ReActState(TypedDict, total=False):
    messages: list[dict]
    steps: list[str]
    pending: dict | None
    final: SystemAnswer | None


class ReActAgent:
    name = "react"

    def __init__(self, llm: ChatModel, tools: dict[str, Any]) -> None:
        self.llm, self.tools = llm, tools
        self.graph = self._build()

    def _system(self) -> str:
        listed = "\n".join(f"- {tool.description}" for tool in self.tools.values())
        return ("You are a travel assistant for travel agents. You can use these tools:\n" + listed + "\n"
                'Each turn reply with JSON only: {"action": "search_fares" or "search_rules", "args": {...}} '
                'to use a tool, or {"action": "final", "answer": {...}} when you can answer. ' + FINAL_INSTRUCTIONS)

    def _agent(self, state: ReActState) -> dict:
        messages, steps = list(state["messages"]), list(state["steps"])
        tool_turns = sum(step != "final" for step in steps)
        if tool_turns >= MAX_STEPS:
            messages.append({"role": "user", "content": "You have used all your tool calls. Give the final answer now."})
            reply = self.llm.chat(messages, max_tokens=80, json_schema=FINAL_SCHEMA)
            return {"messages": messages, "steps": [*steps, "final"], "final": final_answer(reply), "pending": None}
        reply = self.llm.chat(messages, max_tokens=160, json_schema=ACTION_SCHEMA)
        messages.append({"role": "assistant", "content": reply})
        data = parse_json(reply) or {}
        if data.get("action") == "final" or "kind" in data:
            # small models put the final answer under "answer", "args" or at the top level
            payload = (data.get("answer") or data.get("args") or {}) if data.get("action") == "final" else data
            return {"messages": messages, "steps": [*steps, "final"], "final": final_answer(payload),
                    "pending": None}
        return {"messages": messages, "steps": [*steps, str(data.get("action") or "unreadable")],
                "pending": data, "final": None}

    def _tool(self, state: ReActState) -> dict:
        data = state["pending"] or {}
        action, args = data.get("action"), data.get("args") or {}
        tool = self.tools.get(action)
        if tool is None:
            observation = f"error: unknown action {action!r}; use one of {sorted(self.tools)} or final"
        else:
            try:
                observation = tool(**args)
            except TypeError as error:
                observation = f"error: bad arguments for {action}: {error}"
        return {"messages": [*state["messages"], {"role": "user", "content": f"Observation:\n{observation}"}],
                "pending": None}

    def _build(self):
        graph = StateGraph(ReActState)
        graph.add_node("agent", self._agent)
        graph.add_node("tool", self._tool)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", lambda s: END if s.get("final") is not None else "tool", ["tool", END])
        graph.add_edge("tool", "agent")
        return graph.compile()

    def run(self, query: str, as_of: date) -> SystemAnswer:
        state = self.graph.invoke({"messages": [{"role": "system", "content": self._system()},
                                                {"role": "user", "content": f"Today is {as_of.isoformat()}.\n"
                                                                            f"Request: {query}"}],
                                   "steps": [], "pending": None, "final": None},
                                  {"recursion_limit": 4 * MAX_STEPS + 6})
        answer = state["final"]
        answer.steps = state["steps"]
        return answer
