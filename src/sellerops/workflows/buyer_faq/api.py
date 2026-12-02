"""HTTP routes of the buyer help assistant (FAQ), under ``/api/help``.

    GET  /api/help/documents   the public help topics (id and title), for the suggestions
    POST /api/help/ask         {"question": "..."} -> one answer, its sources and the searches

Each question is independent (no thread), so the browser keeps the conversation. A
question takes one step from the demo budget before the model runs. Under
``SELLEROPS_APPROVAL_FAKE=1`` there is no model: the top search result is returned
as the answer, so the page can be tried for free (``mode: "fake"``).
"""

from __future__ import annotations

import logging
import os
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ...settings import get_settings
from ...store.catalog import load_catalog
from ...store.docs import DocIndex, load_docs
from ..approval import api as approval_api
from ..approval.budget import LLMBudget
from .graph import build_buyer_faq_graph, run_question

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/help", tags=["help: buyer FAQ"])

Budget = Annotated[LLMBudget, Depends(approval_api.default_budget)]
Client = Annotated[str, Depends(approval_api.client_key)]


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)


def company_dir() -> Path:
    return get_settings().data_dir / "company"


@lru_cache(maxsize=1)
def faq_index() -> DocIndex:
    """BM25 by default; ``SELLEROPS_FAQ_RETRIEVER=hybrid`` adds the NVIDIA embeddings (needs LLM_API_KEY)."""
    if os.environ.get("SELLEROPS_FAQ_RETRIEVER", "bm25").strip() == "hybrid":
        from ...store.embeddings import make_embedder
        from ...store.semantic import HybridIndex

        return HybridIndex(load_docs(company_dir()), make_embedder())  # type: ignore[return-value]
    return DocIndex.from_directory(company_dir())


def fake_mode() -> bool:
    return os.environ.get("SELLEROPS_APPROVAL_FAKE") == "1"


@lru_cache(maxsize=1)
def faq_graph() -> Any:
    from ...harness.models import get_chat_model
    from ...store.catalog import load_catalog

    return build_buyer_faq_graph(get_chat_model().with_config(tags=["buyer-faq"]), faq_index(),  # type: ignore[arg-type]
                                 catalog=load_catalog())


def _fake_answer(index: DocIndex, question: str) -> dict[str, Any]:
    hits = index.search(question, k=3)
    if not hits:
        return {"action": {"type": "no_answer", "reason": "Tidak ada dokumen yang cocok (mode demo)."},
                "stop_reason": "no_answer", "bad_sources": [],
                "searches": [{"query": question, "hits": []}]}
    top = hits[0]
    return {"action": {"type": "answer", "text": top.text, "sources": [top.doc_id]},
            "stop_reason": "answer", "bad_sources": [],
            "searches": [{"query": question,
                          "hits": [{"doc_id": h.doc_id, "section": h.heading, "text": h.text} for h in hits]}]}


@router.get("/documents")
def documents() -> dict[str, object]:
    docs = load_docs(company_dir())
    return {"documents": [{"id": d.id, "title": d.title} for d in docs]}


@router.post("/ask")
def ask(body: QuestionIn, budget: Budget, client: Client) -> dict[str, Any]:
    budget.take(client)  # raises SellerError("llm_budget_exhausted") -> HTTP 429
    index = faq_index()
    mode = "fake" if fake_mode() else "live"
    try:
        result = _fake_answer(index, body.question) if fake_mode() else run_question(
            faq_graph(), index, body.question, uuid.uuid4().hex, catalog=load_catalog())
    except Exception as error:  # the page shows a friendly message; details stay in the log
        logger.exception("buyer FAQ turn failed")
        raise HTTPException(status_code=503, detail="Asisten sedang tidak bisa menjawab. Coba lagi sebentar.") from error

    action = result["action"] or {}
    excerpts: dict[str, str] = {}  # the passage the search found for each document, shown as a quote
    for search in result["searches"]:
        for hit in search["hits"]:
            excerpts.setdefault(hit["doc_id"], hit["text"])
    catalog = load_catalog()
    sources = []
    for source_id in action.get("sources", []):
        if source_id in index.docs:
            sources.append({"doc_id": source_id, "title": index.docs[source_id].title, "excerpt": excerpts.get(source_id, "")})
        elif (product := catalog.get(source_id)) is not None:
            sources.append({"doc_id": source_id, "title": product["name"], "excerpt": excerpts.get(source_id, "")})
    return {
        "mode": mode,
        "outcome": action.get("type", "none"),
        "text": action.get("text"),
        "reason": action.get("reason"),
        "sources": sources,
        "searches": result["searches"],
        "bad_sources": result["bad_sources"],
        "stop_reason": result["stop_reason"],
    }


def install(app: FastAPI) -> None:
    app.include_router(router)
