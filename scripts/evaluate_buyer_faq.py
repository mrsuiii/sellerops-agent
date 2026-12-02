"""Evaluate the buyer FAQ agent (live LLM, costs money) on data/company/eval.<split>.jsonl.

    python scripts/evaluate_buyer_faq.py                 # dev split, Claude (SELLEROPS_LLM_*)
    python scripts/evaluate_buyer_faq.py --split test    # frozen test split: run once, report it
    python scripts/evaluate_buyer_faq.py --retriever hybrid   # BM25 + NVIDIA embeddings (RRF)

LangSmith tracing is forced off for this run (the monthly trace quota).
Output: ``results/evaluation/buyer-faq-<run_id>-<split>/`` with ``config.json``,
``records.jsonl`` (question, final action, scores) and ``summary.json`` / ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

os.environ["LANGSMITH_TRACING"] = "false"  # before any langchain import

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sellerops.evaluation.faq_answers import score_one, summarize  # noqa: E402
from sellerops.harness.models import get_chat_model  # noqa: E402
from sellerops.harness.tools.faq import Answer, NoAnswer  # noqa: E402
from sellerops.settings import get_settings  # noqa: E402
from sellerops.store.docs import DocIndex, load_docs  # noqa: E402
from sellerops.store.embeddings import make_embedder  # noqa: E402
from sellerops.store.semantic import HybridIndex  # noqa: E402
from sellerops.workflows.buyer_faq.graph import build_buyer_faq_graph, run_question  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--retriever", choices=["bm25", "hybrid"], default="bm25")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    company_dir = settings.data_dir / "company"
    questions = [json.loads(line) for line in
                 (company_dir / f"eval.{args.split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.retriever == "hybrid":
        index = HybridIndex(load_docs(company_dir), make_embedder())
    else:
        index = DocIndex.from_directory(company_dir)
    known = list(index.docs)
    graph = build_buyer_faq_graph(get_chat_model(), index)

    outcomes, records = [], []
    for item in questions:
        error = None
        try:
            result = run_question(graph, index, item["question"], item["id"])
            action = result["action"]
            final = Answer.model_validate(action) if action and action["type"] == "answer" else (
                NoAnswer.model_validate(action) if action and action["type"] == "no_answer" else None)
        except Exception as exc:  # one failed question must not stop the run
            result, final, error = {"action": None, "stop_reason": "error", "bad_sources": []}, None, repr(exc)[:300]
        outcome = score_one(item, final, known)
        outcomes.append(outcome)
        records.append({"id": item["id"], "question": item["question"], "gold": item["doc_id"],
                        "action": result["action"], "stop_reason": result["stop_reason"],
                        "correct": outcome.correct, "hallucinated": outcome.hallucinated,
                        "bad_citation": outcome.bad_citation, "error": error})
        print(f"{item['id']} {'OK ' if outcome.correct else 'x  '} {outcome.kind:9} gold={item['doc_id']}", flush=True)

    summary = {"split": args.split, "retriever": args.retriever, "model": settings.llm_model,
               "effort": settings.llm_effort, **summarize(outcomes)}
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    out = settings.results_dir / "evaluation" / f"buyer-faq-{run_id}-{args.retriever}-{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(settings) | {"split": args.split}, default=str, indent=2),
                                     encoding="utf-8")
    (out / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                       encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"# Buyer FAQ eval: {args.split} ({run_id})", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
