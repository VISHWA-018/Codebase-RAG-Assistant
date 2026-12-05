"""
Hybrid retrieval pipeline:

  1. Semantic search over the vector store
  2. Symbol/keyword (BM25) search
  3. Merge + structural re-rank (boost by symbol_path / node_type / docstring match)
  4. Context expansion (parent class context, call-graph neighbors)

Also supports explicit strategy selection (`auto`, `hybrid`, `semantic`, `bm25`,
`no_rerank`) for RAG Evaluation comparison experiments.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.indexing.vector_store import VectorStore
from src.retrieval.query_classifier import QueryType, classify_query
from src.retrieval.symbol_index import SymbolIndex

CLASS_INTENT_WORDS = ("system", "architecture", "class", "component")
FUNCTION_INTENT_WORDS = ("how does", "how is", "logic", "algorithm", "steps")


@dataclass
class RetrievalResult:
    query_type: str
    chunks: list[dict]           # each: {id, code, metadata, score}
    note: str = ""


def _rerank(query: str, semantic_hits: list[dict], symbol_hits: list[dict], apply_structural_boost: bool = True) -> list[dict]:
    """Merge semantic and BM25 result lists and boost by structural signal match."""
    lowered = query.lower()
    merged: dict[str, dict] = {}

    for hit in semantic_hits:
        dist = hit.get("distance")
        sim = max(0.0, 1.0 - float(dist)) if dist is not None else 0.5
        merged[hit["id"]] = {**hit, "score": sim}

    for hit in symbol_hits:
        existing = merged.get(hit["id"])
        bm25_boost = min(float(hit.get("bm25_score", 0.0)) / 10.0, 0.5)
        if existing:
            existing["score"] += bm25_boost
        else:
            merged[hit["id"]] = {**hit, "score": bm25_boost}

    if apply_structural_boost:
        for hit in merged.values():
            node_type = hit["metadata"].get("node_type", "")
            if any(w in lowered for w in CLASS_INTENT_WORDS) and "class" in node_type:
                hit["score"] += 0.15
            if any(w in lowered for w in FUNCTION_INTENT_WORDS) and "function" in node_type:
                hit["score"] += 0.1
            if hit["metadata"].get("docstring"):
                hit["score"] += 0.05

    return sorted(merged.values(), key=lambda h: h["score"], reverse=True)


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, symbol_index: SymbolIndex):
        self.vector_store = vector_store
        self.symbol_index = symbol_index

    def retrieve(self, query: str, top_k: int = 6, strategy: str = "auto") -> RetrievalResult:
        if strategy == "semantic":
            hits = self.vector_store.semantic_search(query, n_results=top_k)
            formatted = [{**h, "score": max(0.0, 1.0 - float(h.get("distance", 0.5)))} for h in hits]
            return RetrievalResult(query_type="semantic", chunks=formatted, note="Pure semantic vector search.")

        if strategy == "bm25":
            hits = self.symbol_index.search(query, n_results=top_k)
            formatted = [{**h, "score": float(h.get("bm25_score", 0.0))} for h in hits]
            return RetrievalResult(query_type="bm25", chunks=formatted, note="Pure BM25 lexical/symbol search.")

        if strategy == "no_rerank":
            semantic_hits = self.vector_store.semantic_search(query, n_results=top_k * 2)
            symbol_hits = self.symbol_index.search(query, n_results=top_k * 2)
            ranked = _rerank(query, semantic_hits, symbol_hits, apply_structural_boost=False)[:top_k]
            return RetrievalResult(query_type="no_rerank", chunks=ranked, note="Hybrid search without structural re-ranking or context expansion.")

        classified = classify_query(query)

        if strategy == "auto":
            if classified.query_type == QueryType.MODULE_EXPLAIN and classified.file_path:
                norm_path = classified.file_path.replace("\\", "/")
                rows = self.vector_store.get_by_file(norm_path)
                if not rows:
                    rows = self.symbol_index.find_by_file_suffix(norm_path)
                if rows:
                    return RetrievalResult(
                        query_type="module",
                        chunks=[{**r, "score": 1.0} for r in rows],
                        note=f"Assembled all chunks from {classified.file_path} in line order.",
                    )

            if classified.query_type == QueryType.DEPENDENCY and classified.symbol_name:
                hits = self.symbol_index.exact_symbol_match(classified.symbol_name)
                if hits:
                    expanded = self._expand_dependency_context(hits)
                    return RetrievalResult(
                        query_type="dependency",
                        chunks=expanded[: max(top_k, len(hits))],
                        note=f"Used call-graph metadata for symbol '{classified.symbol_name}' — no embedding search needed.",
                    )

            if classified.query_type == QueryType.SYMBOL_LOOKUP and classified.symbol_name:
                exact = self.symbol_index.exact_symbol_match(classified.symbol_name)
                if exact:
                    expanded = self._expand_context(exact[:top_k])
                    return RetrievalResult(
                        query_type="symbol",
                        chunks=expanded,
                        note=f"Direct symbol match for '{classified.symbol_name}'.",
                    )

        semantic_hits = self.vector_store.semantic_search(query, n_results=top_k * 2)
        symbol_hits = self.symbol_index.search(query, n_results=top_k * 2)
        ranked = _rerank(query, semantic_hits, symbol_hits, apply_structural_boost=True)[:top_k]
        expanded = self._expand_context(ranked)
        return RetrievalResult(
            query_type="conceptual",
            chunks=expanded,
            note="Hybrid semantic + symbol search with structural re-ranking.",
        )

    def _expand_context(self, hits: list[dict]) -> list[dict]:
        """If a hit is a method, attach its parent class chunk for context."""
        expanded = list(hits)
        seen_ids = {h["id"] for h in hits}
        for hit in hits:
            parent_class = hit["metadata"].get("parent_class")
            file_path = hit["metadata"].get("file_path")
            if parent_class and file_path:
                class_rows = self.vector_store.get_by_file(file_path)
                for row in class_rows:
                    if row["metadata"].get("symbol_name") == parent_class and row["id"] not in seen_ids:
                        expanded.append({**row, "score": hit.get("score", 0.5) - 0.01})
                        seen_ids.add(row["id"])
        return expanded

    def _expand_dependency_context(self, hits: list[dict]) -> list[dict]:
        """Attach the caller/callee chunks referenced in a hit's call-graph metadata."""
        expanded = list(hits)
        seen_ids = {h["id"] for h in hits}
        for hit in hits:
            related_paths = (hit["metadata"].get("calls", "") + "," + hit["metadata"].get("called_by", "")).split(",")
            for path in filter(None, related_paths):
                rows = self.vector_store.get_by_symbol_path_prefix(path.strip())
                for row in rows:
                    if row["id"] not in seen_ids:
                        expanded.append({**row, "score": 0.4})
                        seen_ids.add(row["id"])
        return expanded
