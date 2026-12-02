from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SELLEROPS_APPROVAL_FAKE", "1")
    monkeypatch.setenv("SELLEROPS_DEMO_MODE", "0")
    from sellerops.settings import get_settings
    from sellerops.store import api as store_api
    from sellerops.workflows.buyer_faq import api as help_api

    get_settings.cache_clear()
    help_api.faq_index.cache_clear()
    with TestClient(store_api.app) as test_client:
        yield test_client
    help_api.faq_index.cache_clear()
    get_settings.cache_clear()


def test_documents_lists_public_topics(client):
    docs = client.get("/api/help/documents").json()["documents"]
    assert len(docs) == 12 and all({"id", "title"} <= d.keys() for d in docs)


def test_fake_mode_answers_from_top_search_hit(client):
    body = client.post("/api/help/ask", json={"question": "Berapa batas waktu retur?"}).json()
    assert body["mode"] == "fake" and body["outcome"] == "answer"
    assert body["sources"][0]["doc_id"] == "retur-tukar"
    assert "7 hari" in body["sources"][0]["excerpt"]
    assert body["searches"][0]["query"] == "Berapa batas waktu retur?"
    assert body["bad_sources"] == []


def test_unknown_topic_is_a_refusal(client):
    body = client.post("/api/help/ask", json={"question": "laptop gaming"}).json()
    assert body["outcome"] == "no_answer" and body["sources"] == []


def test_question_length_is_limited(client):
    assert client.post("/api/help/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/help/ask", json={"question": "x" * 501}).status_code == 422


def test_search_trace_pairs_query_with_hits():
    from langchain_core.messages import AIMessage, ToolMessage

    from sellerops.workflows.buyer_faq.graph import search_trace

    messages = [
        AIMessage("", tool_calls=[{"name": "search_company_docs", "args": {"query": "retur"}, "id": "c1"}]),
        ToolMessage('{"results": [{"doc_id": "retur-tukar", "section": "Batas waktu", "text": "7 hari"}]}',
                    tool_call_id="c1"),
    ]
    assert search_trace(messages) == [
        {"tool": "search_company_docs", "query": "retur",
         "hits": [{"doc_id": "retur-tukar", "section": "Batas waktu", "text": "7 hari"}]}]
