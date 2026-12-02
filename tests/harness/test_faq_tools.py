import pytest
from pydantic import ValidationError

from sellerops.evaluation.faq_answers import score_one, summarize
from sellerops.harness.tools.faq import Answer, NoAnswer, check_sources

KNOWN = ["pengiriman", "retur-tukar", "pembayaran"]


def test_answer_needs_a_source_and_text():
    with pytest.raises(ValidationError):
        Answer(text="Gratis ongkir.", sources=[])
    with pytest.raises(ValidationError):
        Answer(text="", sources=["pengiriman"])


def test_check_sources_flags_unknown_ids():
    assert check_sources(Answer(text="x", sources=["pengiriman"]), KNOWN) == []
    assert check_sources(Answer(text="x", sources=["pengiriman", "fiktif"]), KNOWN) == ["fiktif"]


def test_score_answerable_requires_gold_source():
    right = score_one({"id": "a", "doc_id": "retur-tukar"}, Answer(text="7 hari", sources=["retur-tukar"]), KNOWN)
    wrong = score_one({"id": "b", "doc_id": "retur-tukar"}, Answer(text="x", sources=["pembayaran"]), KNOWN)
    refused = score_one({"id": "c", "doc_id": "retur-tukar"}, NoAnswer(reason="tidak ketemu"), KNOWN)
    assert right.correct and not wrong.correct and not refused.correct
    assert summarize([right, wrong, refused])["wrongly_refused_answerable"] == 1


def test_score_unanswerable_rewards_refusal_and_flags_hallucination():
    refusal = score_one({"id": "u1", "doc_id": None}, NoAnswer(reason="di luar korpus"), KNOWN)
    made_up = score_one({"id": "u2", "doc_id": None}, Answer(text="Ada.", sources=["pembayaran"]), KNOWN)
    assert refusal.correct and not refusal.hallucinated
    assert made_up.hallucinated and not made_up.correct
    summary = summarize([refusal, made_up])
    assert summary["refusal_correct_rate_unanswerable"] == 0.5
    assert summary["hallucination_rate_unanswerable"] == 0.5


def test_fake_citation_is_counted():
    outcome = score_one({"id": "a", "doc_id": "pengiriman"}, Answer(text="x", sources=["pengiriman", "mengarang"]), KNOWN)
    assert outcome.bad_citation and not outcome.correct
    assert summarize([outcome])["bad_citation_count"] == 1
