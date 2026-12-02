import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))

from fake_models import call, fake  # noqa: E402

from sellerops.store.docs import DocIndex  # noqa: E402
from sellerops.workflows.buyer_faq.graph import build_buyer_faq_graph, run_question  # noqa: E402

COMPANY = Path(__file__).resolve().parents[2] / "data" / "company"


def _index():
    return DocIndex.from_directory(COMPANY)


def test_answers_with_a_source_after_searching():
    model = fake(
        call("search_company_docs", {"query": "batas retur", "k": 3}),
        call("answer", {"text": "Pengajuan retur paling lambat 7 hari sejak barang diterima.",
                        "sources": ["retur-tukar"]}),
    )
    index = _index()
    graph = build_buyer_faq_graph(model, index)
    result = run_question(graph, index, "Berapa batas retur?", "t1")
    assert result["action"]["type"] == "answer"
    assert result["action"]["sources"] == ["retur-tukar"]
    assert result["bad_sources"] == []
    assert result["stop_reason"] == "answer"


def test_no_answer_ends_the_turn():
    model = fake(
        call("search_company_docs", {"query": "gaji karyawan"}),
        call("no_answer", {"reason": "tidak ada di dokumen"}),
    )
    index = _index()
    result = run_question(build_buyer_faq_graph(model, index), index, "Berapa gaji karyawan?", "t2")
    assert result["action"] == {"type": "no_answer", "reason": "tidak ada di dokumen"}


def test_made_up_source_is_reported():
    model = fake(call("answer", {"text": "Ada.", "sources": ["dokumen-fiktif"]}))
    index = _index()
    result = run_question(build_buyer_faq_graph(model, index), index, "Apa saja?", "t3")
    assert result["bad_sources"] == ["dokumen-fiktif"]


def test_invalid_answer_is_retried_not_accepted():
    model = fake(
        call("answer", {"text": "Ada.", "sources": []}),  # rejected by the schema
        call("no_answer", {"reason": "tidak ada sumber"}),
    )
    index = _index()
    result = run_question(build_buyer_faq_graph(model, index), index, "Apa saja?", "t4")
    assert result["action"]["type"] == "no_answer"
