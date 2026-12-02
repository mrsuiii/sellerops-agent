import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))

from fake_models import call, fake  # noqa: E402

from sellerops.harness.tools.faq import Answer  # noqa: E402
from sellerops.harness.tools.shop import make_shop_tools  # noqa: E402
from sellerops.store.catalog import Catalog  # noqa: E402
from sellerops.store.docs import DocIndex  # noqa: E402
from sellerops.workflows.buyer_faq.graph import build_buyer_faq_graph, known_sources, run_question  # noqa: E402

COMPANY = Path(__file__).resolve().parents[2] / "data" / "company"
PRODUCTS = [
    {"product_id": "P1", "name": "Dress Hitam", "brand": "A", "category": "dresses", "audience": "women",
     "price_idr": 300000, "discount_percent": 10, "final_price_idr": 270000, "rating": 4.5, "stock": 3,
     "thumbnail": "", "tags": ["hitam"], "description": "Dress hitam untuk acara malam."},
    {"product_id": "P2", "name": "Kemeja Putih", "brand": "B", "category": "shirts", "audience": "men",
     "price_idr": 200000, "discount_percent": 0, "final_price_idr": 200000, "rating": 4.0, "stock": 0,
     "thumbnail": "", "tags": ["putih"], "description": "Kemeja putih katun."},
]


def _catalog():
    return Catalog({"products": PRODUCTS})


def _tools(catalog=None):
    return {tool.name: tool for tool in make_shop_tools(catalog or _catalog())}


def test_search_products_filters_and_returns_summaries():
    out = json.loads(_tools()["search_products"].invoke({"query": "dress", "max_price_idr": 500000}))
    assert [r["product_id"] for r in out["results"]] == ["P1"]
    assert out["results"][0]["final_price_idr"] == 270000 and "description" not in out["results"][0]


def test_recommend_products_only_in_stock():
    out = json.loads(_tools()["recommend_products"].invoke({"query": "kemeja dress"}))
    ids = [r["product_id"] for r in out["results"]]
    assert "P2" not in ids  # out of stock
    assert ids == ["P1"] and "score" in out["results"][0]


def test_get_product_and_not_found():
    tools = _tools()
    assert json.loads(tools["get_product"].invoke({"product_id": "P1"}))["product"]["description"]
    assert json.loads(tools["get_product"].invoke({"product_id": "NOPE"}))["error"] == "not_found"


def test_known_sources_include_products_only_with_catalog(tmp_path):
    index = DocIndex.from_directory(COMPANY)
    assert "P1" not in known_sources(index)
    assert "P1" in known_sources(index, _catalog()) and "retur-tukar" in known_sources(index, _catalog())


def test_agent_answers_product_question_with_product_source():
    index = DocIndex.from_directory(COMPANY)
    model = fake(
        call("search_products", {"query": "dress hitam"}),
        call("answer", {"text": "Dress Hitam harganya Rp 270.000 dan tersedia 3 pcs.", "sources": ["P1"]}),
    )
    graph = build_buyer_faq_graph(model, index, catalog=_catalog())
    result = run_question(graph, index, "Ada dress hitam?", "p1", catalog=_catalog())
    assert result["action"]["sources"] == ["P1"]
    assert result["bad_sources"] == []
    assert result["searches"][0]["tool"] == "search_products"
    assert result["searches"][0]["hits"][0]["doc_id"] == "P1"


def test_made_up_product_id_is_flagged():
    index = DocIndex.from_directory(COMPANY)
    model = fake(call("answer", {"text": "Ada.", "sources": ["ZZZ9"]}))
    graph = build_buyer_faq_graph(model, index, catalog=_catalog())
    result = run_question(graph, index, "Ada?", "p2", catalog=_catalog())
    assert result["bad_sources"] == ["ZZZ9"]


def test_answer_source_schema_accepts_products():
    assert Answer(text="x", sources=["P1"]).sources == ["P1"]
