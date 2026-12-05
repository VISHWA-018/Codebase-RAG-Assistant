"""
Pluggable embedding backends with thread-safe instance caching.

Two implementations are provided:
  - LocalEmbeddingBackend: runs a sentence-transformers model locally, free,
    no API key required. Default backend.
  - OpenAIEmbeddingBackend: uses OpenAI's embedding API, for higher quality
    at the cost of an API key + per-call cost.

Swap backends via the EMBEDDING_BACKEND env var (see .env.example).
"""

from __future__ import annotations

import os
import threading
from abc import ABC, abstractmethod

import src.config  # noqa: F401 - ensures .env is loaded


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
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        return self._dim


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """Uses OpenAI's embedding API. Requires OPENAI_API_KEY to be set."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        from openai import OpenAI

        self._client = OpenAI()
        self._model_name = model_name
        self._dim = 1536 if "small" in model_name else 3072

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(model=self._model_name, input=texts)
        return [d.embedding for d in response.data]

    @property
    def dimension(self) -> int:
        return self._dim


_BACKEND_CACHE: dict[tuple[str, str], EmbeddingBackend] = {}
_CACHE_LOCK = threading.Lock()


def get_embedding_backend(
    backend_override: str | None = None,
    model_override: str | None = None,
) -> EmbeddingBackend:
    """Return a cached EmbeddingBackend instance for the configured provider/model."""
    backend = (backend_override or os.getenv("EMBEDDING_BACKEND", "local")).lower()
    if backend == "openai":
        model_name = model_override or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    else:
        backend = "local"
        model_name = model_override or os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    key = (backend, model_name)
    with _CACHE_LOCK:
        cached = _BACKEND_CACHE.get(key)
        if cached is not None:
            return cached
        if backend == "openai":
            instance: EmbeddingBackend = OpenAIEmbeddingBackend(model_name=model_name)
        else:
            instance = LocalEmbeddingBackend(model_name=model_name)
        _BACKEND_CACHE[key] = instance
        return instance


def clear_embedding_cache() -> None:
    with _CACHE_LOCK:
        _BACKEND_CACHE.clear()
