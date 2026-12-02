from sellerops.store.docs import Doc, DocIndex, Hit
from sellerops.store.semantic import DenseIndex, HybridIndex, rrf_fuse

CONCEPTS = [("retur", "return", "tukar"), ("parfum", "perfume", "wangi"), ("ongkir", "shipping", "kirim")]


class ConceptEmbedder:
    """Toy embedder: one dimension per concept, so 'return' and 'retur' land on the same axis."""

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        words = text.lower()
        return [1.0 if any(w in words for w in group) else 0.0 for group in CONCEPTS]


def _doc(doc_id, body):
    return Doc(doc_id, doc_id.title(), "public", "2026-11-29", body)


DOCS = [
    _doc("retur-tukar", "## Batas\nRetur dalam 7 hari sejak barang diterima."),
    _doc("perawatan", "## Parfum\nSimpan parfum di tempat sejuk."),
    _doc("pengiriman", "## Estimasi\nOngkir dihitung saat checkout."),
]


def test_dense_finds_cross_language_match():
    hits = DenseIndex(DOCS, ConceptEmbedder()).search("How do I return an item?", k=3)
    assert hits[0].doc_id == "retur-tukar"
    assert DocIndex(DOCS).search("How do I return an item?") == []  # lexical misses it


def test_dense_empty_query_and_empty_corpus():
    assert DenseIndex(DOCS, ConceptEmbedder()).search("   ") == []
    assert DenseIndex([], ConceptEmbedder()).search("retur") == []


def test_rrf_rewards_documents_ranked_high_by_both():
    a = [Hit("x", 9, "", ""), Hit("y", 8, "", "")]
    b = [Hit("y", 0.9, "", ""), Hit("z", 0.8, "", "")]
    fused = rrf_fuse([a, b])
    assert [h.doc_id for h in fused][0] == "y"  # second in one list, first in the other, beats first in one list only
    assert rrf_fuse([a, b], top=1)[0].doc_id == "y"


def test_hybrid_uses_both_retrievers():
    hits = HybridIndex(DOCS, ConceptEmbedder()).search("perfume", k=3)
    assert hits[0].doc_id == "perawatan"  # lexical and dense agree
    cross = HybridIndex(DOCS, ConceptEmbedder()).search("return", k=3)
    assert cross[0].doc_id == "retur-tukar"  # only dense sees it
