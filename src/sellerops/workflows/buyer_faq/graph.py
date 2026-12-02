"""Buyer FAQ agent: ``harness.build_agent_graph`` with one retrieval tool and two terminal tools.

Flow (the generic graph does the routing): model → search_company_docs (0..n times) →
model → answer | no_answer (ends the turn). A plain-text reply also ends the turn, but the
prompt tells the model to use the terminal tools, and ``run_question`` reports it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage

from ...harness.graph import build_agent_graph
from ...harness.state import AgentContext
from ...harness.tools.faq import FAQ_TERMINAL_TOOLS, Answer, check_sources, make_faq_tools
from ...store.docs import DocIndex
from .prompts import BUYER_FAQ_SYSTEM_PROMPT


def build_buyer_faq_graph(model: BaseChatModel, index: DocIndex, *, checkpointer: Any = None,
                          max_steps: int = 6) -> Any:
    return build_agent_graph(
        model,
        make_faq_tools(index.search),
        system_prompt=BUYER_FAQ_SYSTEM_PROMPT,
        terminal_tools=FAQ_TERMINAL_TOOLS,
        max_steps=max_steps,
        checkpointer=checkpointer,
    )


def run_question(graph: Any, index: DocIndex, question: str, thread_id: str) -> dict[str, Any]:
    """Ask one question. Returns the terminal action plus checks and the search trace.

    ``bad_sources``: cited doc_ids that are not in the corpus (the answer is not trusted).
    ``stop_reason``: the terminal tool name, or why the turn ended without one.
    ``searches``: each search_company_docs call with its query and the documents it returned.
    """
    state = graph.invoke(
        {"messages": [HumanMessage(question)]},
        {"configurable": {"thread_id": f"buyer-faq-{thread_id}"}},
        context=AgentContext(user_id="buyer", store_id="kala-studio"),
    )
    action = state.get("final_action")
    result: dict[str, Any] = {"action": action, "stop_reason": state.get("stop_reason"), "bad_sources": [],
                              "searches": search_trace(state.get("messages", []))}
    if action and action["type"] == "answer":
        result["bad_sources"] = check_sources(Answer.model_validate(action), index.docs)
    return result


def search_trace(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Pair each search call (query) with its tool result (documents), in order."""
    trace: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call["name"] == "search_company_docs":
                entry = {"query": call["args"].get("query", ""), "hits": []}
                by_id[call["id"]] = entry
                trace.append(entry)
        if isinstance(message, ToolMessage) and message.tool_call_id in by_id:
            payload = json.loads(message.content) if isinstance(message.content, str) else {}
            by_id[message.tool_call_id]["hits"] = [
                {"doc_id": row["doc_id"], "section": row["section"], "text": row["text"]}
                for row in payload.get("results", [])
            ]
    return trace
