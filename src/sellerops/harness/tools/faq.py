"""Terminal tools for the buyer FAQ agent: an answer with sources, or an explicit refusal.

The graph ends the turn when one of these is called (the same contract as ``final``
in the seller agent). The schemas make a sourceless answer impossible: ``sources``
must hold at least one document id. ``check_sources`` then rejects ids that are
not in the corpus, so a made-up citation cannot pass.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field


class Answer(BaseModel):
    """Answer the buyer using only the retrieved FAQ passages. Cite every document the answer relies on.

    Do not add facts from outside the passages. If the passages do not contain the answer,
    call no_answer instead of guessing.
    """

    model_config = ConfigDict(title="answer")

    text: str = Field(min_length=1, max_length=1200, description="The answer, in the buyer's language.")
    sources: list[str] = Field(
        min_length=1, max_length=5,
        description="doc_id of each help document, or product_id of each product, the answer relies on.",
    )

    def to_action(self) -> dict[str, Any]:
        return {"type": "answer", **self.model_dump()}


class NoAnswer(BaseModel):
    """The passages do not answer the question. Use this instead of guessing, for example for
    questions about things the store does not offer or facts it does not publish."""

    model_config = ConfigDict(title="no_answer")

    reason: str = Field(min_length=1, max_length=300, description="Short reason, for the team's log.")

    def to_action(self) -> dict[str, Any]:
        return {"type": "no_answer", **self.model_dump()}


def check_sources(answer: Answer, known_doc_ids: Iterable[str]) -> list[str]:
    """Source ids that are not in the corpus. An empty list means every citation is real."""
    known = set(known_doc_ids)
    return [doc_id for doc_id in answer.sources if doc_id not in known]


FAQ_TERMINAL_TOOLS: tuple[type[BaseModel], ...] = (Answer, NoAnswer)


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=300, description="The buyer's question, as written.")
    k: int = Field(default=3, ge=1, le=5, description="How many documents to return.")


SEARCH_DESCRIPTION = (
    "Search Kala Studio's public help documents (shipping, returns, size guide, payments, warranty, "
    "care, order tracking, vouchers, cancellations, privacy). Returns the best-matching documents with "
    "doc_id, title, section and text. Use the text to answer; cite doc_id in answer.sources."
)


def make_faq_tools(search: Callable[[str, int], Sequence[Any]]) -> list[BaseTool]:
    """``search_company_docs`` over an injected search function (``DocIndex.search`` in production).

    The function returns hits with ``doc_id``, ``heading`` and ``text`` attributes and a
    ``score``. Results go back to the model as JSON.
    """

    def run(query: str, k: int = 3) -> str:
        hits = search(query, k)
        rows = [
            {"doc_id": h.doc_id, "section": h.heading, "text": h.text, "score": round(h.score, 3)}
            for h in hits
        ]
        return json.dumps({"results": rows}, ensure_ascii=False)

    tool = StructuredTool.from_function(run, name="search_company_docs", description=SEARCH_DESCRIPTION,
                                        args_schema=SearchArgs)
    return [tool]
