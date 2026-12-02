from pathlib import Path

import pytest

from sellerops.evaluation.retrieval import abstains, recall_at_k, reciprocal_rank
from sellerops.store.docs import DocIndex, chunk_doc, load_docs, parse_doc

ROOT = Path(__file__).resolve().parents[2]
COMPANY = ROOT / "data" / "company"


def _doc(doc_id: str, audience: str = "public", body: str = "## A\nisi a\n## B\nisi b") -> str:
    return f"---\nid: {doc_id}\ntitle: Judul {doc_id}\naudience: {audience}\nupdated: 2026-11-29\n---\n{body}\n"


def test_parse_doc_reads_frontmatter_and_body():
    doc = parse_doc(_doc("x"), "x.md")
    assert (doc.id, doc.title, doc.audience) == ("x", "Judul x", "public")
    assert doc.body.startswith("## A")


@pytest.mark.parametrize("text", ["tanpa frontmatter", "---\nid: x\n", "---\nid: x\ntitle: T\n---\n"])
def test_parse_doc_rejects_malformed_files(text):
    with pytest.raises(ValueError):
        parse_doc(text, "bad.md")


def test_chunk_per_heading_with_intro():
    doc = parse_doc(_doc("x", body="Pembuka.\n## A\nisi a\n## Kosong\n## B\nisi b"), "x.md")
    chunks = chunk_doc(doc)
    assert [c.heading for c in chunks] == ["", "A", "B"]  # empty section dropped
    assert chunks[0].text == "Pembuka."


def test_load_docs_keeps_only_public(tmp_path):
    (tmp_path / "a.md").write_text(_doc("a", "public"), encoding="utf-8")
    (tmp_path / "b.md").write_text(_doc("b", "internal"), encoding="utf-8")
    assert [d.id for d in load_docs(tmp_path)] == ["a"]
    assert [d.id for d in load_docs(tmp_path, audience=None)] == ["a", "b"]


def test_load_docs_rejects_duplicate_ids(tmp_path):
    (tmp_path / "a.md").write_text(_doc("same"), encoding="utf-8")
    (tmp_path / "b.md").write_text(_doc("same"), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_docs(tmp_path)


def test_search_ranks_document_by_matching_chunk(tmp_path):
    (tmp_path / "retur.md").write_text(
        _doc("retur", body="## Batas\nPengajuan retur dalam 7 hari sejak barang diterima."), encoding="utf-8")
    (tmp_path / "lain.md").write_text(_doc("lain", body="## Umum\nTentang toko."), encoding="utf-8")
    index = DocIndex.from_directory(tmp_path)
    hits = index.search("batas retur 7 hari")
    assert hits and hits[0].doc_id == "retur"
    assert index.search("laptop") == []  # no query term in the corpus: abstain


def test_company_corpus_and_eval_sets_are_consistent():
    docs = load_docs(COMPANY)
    doc_ids = {d.id for d in docs}
    assert len(docs) == 12
    assert all(d.audience == "public" for d in docs)
    import json

    rows = {}
    for split in ("dev", "test"):
        rows[split] = [json.loads(line) for line in (COMPANY / f"eval.{split}.jsonl").read_text().splitlines()]
    assert (len(rows["dev"]), len(rows["test"])) == (15, 10)
    all_ids = [r["id"] for rows_ in rows.values() for r in rows_]
    assert len(all_ids) == len(set(all_ids))
    for row in rows["dev"] + rows["test"]:
        assert row["doc_id"] is None or row["doc_id"] in doc_ids, row
    assert sum(r["doc_id"] is None for rows_ in rows.values() for r in rows_) == 3  # d13 (tentang-kala) and d15 (pembayaran) are answerable


def test_retrieval_metrics():
    ranked = ["b", "a", "c"]
    assert recall_at_k(ranked, "a", 1) == 0.0 and recall_at_k(ranked, "a", 2) == 1.0
    assert reciprocal_rank(ranked, "a") == 0.5 and reciprocal_rank(ranked, "z") == 0.0
    from sellerops.store.docs import Hit

    assert abstains([], 0.0)
    assert not abstains([Hit("a", 2.0, "", "")], 1.0)
    assert abstains([Hit("a", 0.5, "", "")], 1.0)
