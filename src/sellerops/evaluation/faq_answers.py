"""Score the buyer FAQ agent's final call against the labeled question.

Per question, the final call is one of:
- ``answer`` (with sources), or
- ``no_answer`` (refusal), or
- nothing (the agent stopped without a terminal tool).

Answerable (gold doc_id): correct = an answer whose sources include the gold document
and contain no unknown ids. Unanswerable (gold None): correct = a refusal.
Hallucination = an answer to an unanswerable question.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..harness.tools.faq import Answer, NoAnswer, check_sources


@dataclass(frozen=True)
class Outcome:
    id: str
    gold: str | None
    kind: str  # "answer" | "no_answer" | "none"
    correct: bool
    hallucinated: bool
    bad_citation: bool


def score_one(item: dict, final: Answer | NoAnswer | None, known_doc_ids: Sequence[str]) -> Outcome:
    gold = item["doc_id"]
    if isinstance(final, Answer):
        bad = bool(check_sources(final, known_doc_ids))
        if gold is None:
            return Outcome(item["id"], gold, "answer", False, True, bad)
        return Outcome(item["id"], gold, "answer", gold in final.sources and not bad, False, bad)
    if isinstance(final, NoAnswer):
        return Outcome(item["id"], gold, "no_answer", gold is None, False, False)
    return Outcome(item["id"], gold, "none", False, False, False)


def summarize(outcomes: Sequence[Outcome]) -> dict[str, float | int]:
    answerable = [o for o in outcomes if o.gold is not None]
    unanswerable = [o for o in outcomes if o.gold is None]

    def rate(xs: Sequence[bool]) -> float:
        return round(sum(xs) / len(xs), 3) if xs else 0.0

    return {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answer_correct_rate": rate([o.correct for o in answerable]),
        "wrongly_refused_answerable": sum(o.kind == "no_answer" for o in answerable),
        "refusal_correct_rate_unanswerable": rate([o.correct for o in unanswerable]),
        "hallucination_rate_unanswerable": rate([o.hallucinated for o in unanswerable]),
        "bad_citation_count": sum(o.bad_citation for o in outcomes),
        "no_terminal_call": sum(o.kind == "none" for o in outcomes),
    }
