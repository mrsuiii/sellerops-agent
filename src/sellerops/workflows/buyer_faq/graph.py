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
from ...harness.tools.shop import make_shop_tools
from ...store.catalog import Catalog
from ...store.docs import DocIndex
from .prompts import BUYER_FAQ_SYSTEM_PROMPT


def build_buyer_faq_graph(model: BaseChatModel, index: DocIndex, *, catalog: Catalog | None = None,
                          checkpointer: Any = None, max_steps: int = 6) -> Any:
    """The buyer agent. Without ``catalog`` it only answers from help documents."""
    tools = [*make_faq_tools(index.search), *(make_shop_tools(catalog) if catalog is not None else [])]
    return build_agent_graph(
        model,
        tools,
        system_prompt=BUYER_FAQ_SYSTEM_PROMPT,
        terminal_tools=FAQ_TERMINAL_TOOLS,
        max_steps=max_steps,
        checkpointer=checkpointer,
    )


def known_sources(index: DocIndex, catalog: Catalog | None = None) -> set[str]:
    """Ids an answer may cite: help document ids, and product ids when the shop tools are on."""
    ids = set(index.docs)
    if catalog is not None:
        ids |= {p["product_id"] for p in catalog.products}
    return ids


def run_question(graph: Any, index: DocIndex, question: str, thread_id: str,
                 catalog: Catalog | None = None) -> dict[str, Any]:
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
        result["bad_sources"] = check_sources(Answer.model_validate(action), known_sources(index, catalog))
    return result


SEARCH_TOOLS = {"search_company_docs", "search_products", "recommend_products"}


def search_trace(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Pair each search call (query) with its tool result, in order.

    Help-document hits: ``doc_id``, ``section``, ``text``. Product hits use the same keys:
    ``doc_id`` holds the product_id, ``section`` the product name, ``text`` the price line.
    """
    trace: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call["name"] in SEARCH_TOOLS:
                query = call["args"].get("query") or call["args"].get("similar_to") or ""
                entry = {"tool": call["name"], "query": query, "hits": []}
                by_id[call["id"]] = entry
                trace.append(entry)
        if isinstance(message, ToolMessage) and message.tool_call_id in by_id:
            payload = json.loads(message.content) if isinstance(message.content, str) else {}
            by_id[message.tool_call_id]["hits"] = [_hit(row) for row in payload.get("results", [])]
    return trace


def _hit(row: dict[str, Any]) -> dict[str, Any]:
    if "doc_id" in row:
        return {"doc_id": row["doc_id"], "section": row["section"], "text": row["text"]}
    price = f"Rp {row.get('final_price_idr', 0):,}".replace(",", ".")
    return {"doc_id": row["product_id"], "section": row.get("name", ""), "text": f"{price}, stok {row.get('stock', 0)}"}
