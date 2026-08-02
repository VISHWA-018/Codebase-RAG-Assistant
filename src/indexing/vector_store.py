"""
Vector store wrapper around ChromaDB (local, persistent, free to self-host).

Stores each chunk's embedding alongside its full metadata (Section 4 of the
spec) so retrieval can combine similarity search with metadata filters
(language, file path, symbol path prefix, node type).
"""

from __future__ import annotations

import chromadb
from chromadb.config import Settings

from src.indexing.embeddings import EmbeddingBackend
from src.parsing.chunker import CodeChunk

COLLECTION_NAME = "codebase_chunks"


class VectorStore:
    def __init__(self, persist_dir: str, embedding_backend: EmbeddingBackend):
        self._client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
        self._embedder = embedding_backend
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[CodeChunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.embedding_text() for c in batch]
            vectors = self._embedder.embed(texts)
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors,
                documents=[c.code for c in batch],
                metadatas=[c.to_metadata() for c in batch],
            )

    def semantic_search(self, query: str, n_results: int = 10, where: dict | None = None) -> list[dict]:
        query_vector = self._embedder.embed([query])[0]
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where,
        )
        return _format_results(results)

    def get_by_symbol_path_prefix(self, prefix: str, n_results: int = 50) -> list[dict]:
        """Metadata-only lookup, no embedding search — used for exact symbol/file scoping."""
        results = self._collection.get(where={"symbol_path": {"$eq": prefix}})
        return _format_get_results(results)

    def get_by_file(self, file_path: str) -> list[dict]:
        results = self._collection.get(where={"file_path": {"$eq": file_path}})
        rows = _format_get_results(results)
        return sorted(rows, key=lambda r: r["metadata"]["start_line"])

    def count(self) -> int:
        return self._collection.count()


def _format_results(chroma_result: dict) -> list[dict]:
    out = []
    ids = chroma_result.get("ids", [[]])[0]
    docs = chroma_result.get("documents", [[]])[0]
    metas = chroma_result.get("metadatas", [[]])[0]
    distances = chroma_result.get("distances", [[]])[0]
    for i in range(len(ids)):
        out.append({
            "id": ids[i],
            "code": docs[i],
            "metadata": metas[i],
            "distance": distances[i],
        })
    return out


def _format_get_results(chroma_result: dict) -> list[dict]:
    out = []
    ids = chroma_result.get("ids", [])
    docs = chroma_result.get("documents", [])
    metas = chroma_result.get("metadatas", [])
    for i in range(len(ids)):
        out.append({"id": ids[i], "code": docs[i], "metadata": metas[i]})
    return out
