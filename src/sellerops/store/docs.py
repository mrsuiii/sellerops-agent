"""Company knowledge for the buyer agent: markdown FAQ documents with BM25 retrieval.

Documents live in ``data/company/*.md``. Each starts with frontmatter (``id``,
``title``, ``audience``, ``updated``). ``DocIndex`` indexes only documents with
``audience: public``, so internal material never reaches a buyer.

Chunking: one chunk per ``##`` heading (plus an intro chunk before the first
heading). Retrieval scores chunks with the same BM25 as the product search, then
ranks documents by their best chunk.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .catalog import BM25

REQUIRED_FIELDS = ("id", "title", "audience", "updated")


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    audience: str
    updated: str
    body: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    heading: str  # "" for the intro before the first ## heading
    text: str


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    heading: str
    text: str


def parse_doc(text: str, source: str = "<doc>") -> Doc:
    """Split frontmatter from the body. Raises ValueError on a malformed or incomplete file."""
    if not text.startswith("---\n"):
        raise ValueError(f"{source}: missing frontmatter")
    head, separator, body = text[4:].partition("\n---\n")
    if not separator:
        raise ValueError(f"{source}: frontmatter is not closed")
    meta: dict[str, str] = {}
    for line in head.splitlines():
        key, colon, value = line.partition(":")
        if not colon or not key.strip():
            raise ValueError(f"{source}: bad frontmatter line {line!r}")
        meta[key.strip()] = value.strip()
    missing = [field for field in REQUIRED_FIELDS if not meta.get(field)]
    if missing:
        raise ValueError(f"{source}: missing frontmatter fields {missing}")
    return Doc(meta["id"], meta["title"], meta["audience"], meta["updated"], body.strip())


def load_docs(directory: Path, audience: str | None = "public") -> list[Doc]:
    """All documents in ``directory`` with the given audience (``None`` keeps every audience)."""
    docs = [parse_doc(path.read_text(encoding="utf-8"), path.name) for path in sorted(directory.glob("*.md"))]
    ids = [doc.id for doc in docs]
    duplicates = sorted({doc_id for doc_id in ids if ids.count(doc_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate document ids: {duplicates}")
    return [doc for doc in docs if audience is None or doc.audience == audience]


def chunk_doc(doc: Doc) -> list[Chunk]:
    """Split a document at ``##`` headings; empty sections are dropped."""
    chunks: list[Chunk] = []
    heading = ""
    lines: list[str] = []

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            chunks.append(Chunk(doc.id, doc.title, heading, text))

    for line in doc.body.splitlines():
        if line.startswith("## "):
            flush()
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    flush()
    return chunks


class DocIndex:
    """BM25 over the chunks of a document set; ``search`` returns documents ranked by best chunk."""

    def __init__(self, docs: Iterable[Doc]) -> None:
        self.docs = {doc.id: doc for doc in docs}
        self.chunks = [chunk for doc in self.docs.values() for chunk in chunk_doc(doc)]
        # Title and heading are repeated so they weigh more, as the product search does.
        self._bm25 = BM25(f"{c.title} {c.heading} {c.heading} {c.text}" for c in self.chunks)

    @classmethod
    def from_directory(cls, directory: Path, audience: str | None = "public") -> DocIndex:
        return cls(load_docs(directory, audience))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Top ``k`` documents with a positive score. An empty list means no term of the query matched."""
        best: dict[str, Hit] = {}
        for index, chunk in enumerate(self.chunks):
            score = self._bm25.score(query, index) if query.strip() else 0.0
            if score <= 0:
                continue
            current = best.get(chunk.doc_id)
            if current is None or score > current.score:
                best[chunk.doc_id] = Hit(chunk.doc_id, score, chunk.heading, chunk.text)
        return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]
