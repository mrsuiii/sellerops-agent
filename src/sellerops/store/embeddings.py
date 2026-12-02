"""Embeddings for document retrieval, from the NVIDIA OpenAI-compatible endpoint.

Documents and queries are embedded differently (``input_type`` ``passage`` and
``query``), which NVIDIA's retrieval models expect. Anthropic has no embedding API.
Model id: ``SELLEROPS_EMBED_MODEL`` (default ``nvidia/nemotron-3.5-embed-1b``).
The key is ``LLM_API_KEY``, read from the environment (never printed).
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import httpx

from ..settings import get_settings

BATCH = 64


class NvidiaEmbedder:
    def __init__(self, model: str, base_url: str, api_key: str, timeout: float = 60.0) -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY is not set")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._timeout = timeout

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(list(texts), "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            batch = texts[start:start + BATCH]
            response = httpx.post(
                f"{self.base_url}/embeddings",
                headers=self._headers,
                json={"model": self.model, "input": batch, "input_type": input_type, "encoding_format": "float"},
                timeout=self._timeout,
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            vectors.extend(row["embedding"] for row in rows)
        return vectors


def make_embedder() -> NvidiaEmbedder:
    settings = get_settings()
    model = os.environ.get("SELLEROPS_EMBED_MODEL", "").strip() or "nvidia/nemotron-3.5-embed-1b"
    return NvidiaEmbedder(model, settings.llm_base_url, os.environ.get("LLM_API_KEY", ""))
