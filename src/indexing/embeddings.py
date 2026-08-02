"""
Pluggable embedding backends.

Two implementations are provided:
  - LocalEmbeddingBackend: runs a sentence-transformers model locally, free,
    no API key required. Default backend.
  - OpenAIEmbeddingBackend: uses OpenAI's embedding API, for higher quality
    at the cost of an API key + per-call cost.

Swap backends via the EMBEDDING_BACKEND env var (see .env.example).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod


class EmbeddingBackend(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError


class LocalEmbeddingBackend(EmbeddingBackend):
    """
    Local, free embedding model via sentence-transformers.
    Default model: 'all-MiniLM-L6-v2' (fast, 384-dim, good baseline).
    For better code-retrieval quality, swap in a code-tuned model such as
    'flax-sentence-embeddings/st-codesearch-distilroberta-base'.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # imported lazily
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        return self._dim


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """Uses OpenAI's embedding API. Requires OPENAI_API_KEY to be set."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        from openai import OpenAI  # imported lazily
        self._client = OpenAI()
        self._model_name = model_name
        self._dim = 1536 if "small" in model_name else 3072

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model_name, input=texts)
        return [d.embedding for d in response.data]

    @property
    def dimension(self) -> int:
        return self._dim


def get_embedding_backend() -> EmbeddingBackend:
    backend = os.getenv("EMBEDDING_BACKEND", "local").lower()
    if backend == "openai":
        return OpenAIEmbeddingBackend(model_name=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    return LocalEmbeddingBackend(model_name=os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
