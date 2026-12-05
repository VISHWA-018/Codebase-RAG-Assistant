"""
Vector store wrapper around ChromaDB (local, persistent, free to self-host).

Stores each chunk's embedding alongside its full metadata so retrieval can
combine similarity search with metadata filters, incremental file deletion,
and safe empty-collection handling.
"""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings

from src.indexing.embeddings import EmbeddingBackend
from src.parsing.chunker import CodeChunk

COLLECTION_NAME = "codebase_chunks"


class VectorStore:
    def __init__(self, persist_dir: str, embedding_backend: EmbeddingBackend):
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._embedder = embedding_backend
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[CodeChunk], batch_size: int = 64) -> None:
        if not chunks:
            return
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.embedding_text() for c in batch]
            vectors = self._embedder.embed(texts)
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors,
                documents=[c.code for c in batch],
                metadatas=[c.to_metadata() for c in batch],
            )

    def delete_by_file(self, file_path: str) -> None:
        """Remove all chunks belonging to a given repository-relative file path."""
        norm = file_path.replace("\\", "/")
        try:
            self._collection.delete(where={"file_path": {"$eq": norm}})
        except Exception:
            pass

    def delete_by_files(self, file_paths: list[str]) -> None:
        for fp in file_paths:
            self.delete_by_file(fp)

    def delete_by_ids(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        self._collection.delete(ids=chunk_ids)

    def reset_collection(self) -> None:
        """Delete and recreate the collection for a clean full re-index."""
        try:
            self._client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def semantic_search(self, query: str, n_results: int = 10, where: dict | None = None) -> list[dict]:
        total = self.count()
        if total == 0 or n_results <= 0:
            return []
        effective_n = min(n_results, total)
        query_vector = self._embedder.embed([query])[0]
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=effective_n,
            where=where,
        )
        return _format_results(results)

    def get_by_symbol_path_prefix(self, prefix: str, n_results: int = 50) -> list[dict]:
        """Exact symbol_path lookup (kept name for backward compatibility)."""
        if not prefix or self.count() == 0:
            return []
        results = self._collection.get(where={"symbol_path": {"$eq": prefix}}, limit=n_results)
        return _format_get_results(results)

    def get_by_file(self, file_path: str) -> list[dict]:
        if not file_path or self.count() == 0:
            return []
        results = self._collection.get(where={"file_path": {"$eq": file_path}})
        rows = _format_get_results(results)
        return sorted(rows, key=lambda r: r["metadata"].get("start_line", 0))

    def get_all_embeddings(self) -> dict[str, list[float]]:
        """Return mapping of chunk_id -> embedding vector for stored chunks."""
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["embeddings"])
        ids = data.get("ids") or []
        embeddings = data.get("embeddings")
        if embeddings is None:
            return {}
        out: dict[str, list[float]] = {}
        for cid, vec in zip(ids, embeddings):
            if vec is not None:
                out[cid] = list(vec)
        return out

    def count(self) -> int:
        return self._collection.count()


def _format_results(chroma_result: dict[str, Any]) -> list[dict]:
    out = []
    ids = chroma_result.get("ids", [[]])[0]
    docs = chroma_result.get("documents", [[]])[0]
    metas = chroma_result.get("metadatas", [[]])[0]
    distances = chroma_result.get("distances", [[]])[0]
    for i in range(len(ids)):
        out.append(
            {
                "id": ids[i],
                "code": docs[i],
                "metadata": metas[i],
                "distance": distances[i],
            }
        )
    return out


def _format_get_results(chroma_result: dict[str, Any]) -> list[dict]:
    out = []
    ids = chroma_result.get("ids", [])
    docs = chroma_result.get("documents", [])
    metas = chroma_result.get("metadatas", [])
    for i in range(len(ids)):
        out.append({"id": ids[i], "code": docs[i], "metadata": metas[i]})
    return out
