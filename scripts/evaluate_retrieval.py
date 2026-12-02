"""Evaluate the buyer FAQ retriever (BM25) on a split of data/company/eval.<split>.jsonl.

    python scripts/evaluate_retrieval.py                     # dev split
    python scripts/evaluate_retrieval.py --split test        # frozen test split: run once per change, report it
    python scripts/evaluate_retrieval.py --threshold 1.0     # abstain when the best score is below 1.0
    python scripts/evaluate_retrieval.py --retriever dense   # NVIDIA embeddings (paid API call per query)
    python scripts/evaluate_retrieval.py --retriever hybrid  # BM25 + dense, fused with RRF

No LLM calls, no cost. Output: ``results/evaluation/retrieval-<run_id>-<split>/`` with
``config.json``, ``records.jsonl`` (one question per line), ``summary.json``, ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sellerops.evaluation.retrieval import abstains, mean, recall_at_k, reciprocal_rank  # noqa: E402
from sellerops.settings import get_settings  # noqa: E402
from sellerops.store.docs import DocIndex, load_docs  # noqa: E402
from sellerops.store.embeddings import make_embedder  # noqa: E402
from sellerops.store.semantic import DenseIndex, HybridIndex  # noqa: E402


def build_index(retriever: str, company_dir: Path):
    """Public documents only, whatever the retriever."""
    if retriever == "bm25":
        return DocIndex.from_directory(company_dir)
    docs = load_docs(company_dir)
    embedder = make_embedder()
    return DenseIndex(docs, embedder) if retriever == "dense" else HybridIndex(docs, embedder)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5], help="cut-offs for recall@k")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="abstain when the best score is below this (score scale depends on the retriever)")
    return parser.parse_args()


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    settings = get_settings()
    company_dir = settings.data_dir / "company"
    questions = load_questions(company_dir / f"eval.{args.split}.jsonl")
    index = build_index(args.retriever, company_dir)

    records = []
    for item in questions:
        hits = index.search(item["question"], k=max(args.k))
        ranked = [hit.doc_id for hit in hits]
        gold = item["doc_id"]
        record = {"id": item["id"], "question": item["question"], "gold": gold,
                  "top": [{"doc_id": h.doc_id, "score": round(h.score, 3), "heading": h.heading} for h in hits[:3]]}
        if gold is None:
            record["abstained"] = abstains(hits, args.threshold)
        else:
            for k in args.k:
                record[f"recall@{k}"] = recall_at_k(ranked, gold, k)
            record["rr"] = reciprocal_rank(ranked, gold)
            record["abstained"] = abstains(hits, args.threshold)
        records.append(record)

    answerable = [r for r in records if r["gold"] is not None]
    unanswerable = [r for r in records if r["gold"] is None]
    summary = {
        "split": args.split,
        "retriever": args.retriever,
        "threshold": args.threshold,
        "documents": len({c.doc_id for c in index.chunks}),
        "chunks": len(index.chunks),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        **{f"recall@{k}": round(mean([r[f"recall@{k}"] for r in answerable]), 3) for k in args.k},
        "mrr": round(mean([r["rr"] for r in answerable]), 3),
        "abstain_rate_unanswerable": round(mean([float(r["abstained"]) for r in unanswerable]), 3),
        "false_abstain_answerable": sum(r["abstained"] for r in answerable),
    }

    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    out = settings.results_dir / "evaluation" / f"retrieval-{run_id}-{args.retriever}-{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(settings) | {"k": args.k, "split": args.split, "retriever": args.retriever},
                                                default=str, indent=2), encoding="utf-8")
    (out / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                       encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"# Retrieval eval: {args.retriever} / {args.split} ({run_id})", "", "| metric | value |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in summary.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
