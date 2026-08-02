"""
Symbol/keyword index (BM25) — complements semantic search by catching exact
identifier matches that embeddings can under-weight (e.g. a query containing
the literal function name `validate_session_token`).
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.parsing.chunker import CodeChunk

TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _split_identifier(identifier: str) -> list[str]:
    """Split snake_case / camelCase identifiers into sub-tokens for better recall."""
    snake_parts = identifier.replace("-", "_").split("_")
    tokens: list[str] = []
    for part in snake_parts:
        camel_parts = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", part)
        tokens.extend(t.lower() for t in (camel_parts or [part]) if t)
    return tokens


def _tokenize(text: str) -> list[str]:
    raw_tokens = TOKEN_PATTERN.findall(text)
    tokens: list[str] = []
    for t in raw_tokens:
        tokens.extend(_split_identifier(t))
    return tokens


class SymbolIndex:
    def __init__(self, chunks: list[CodeChunk]):
        self._chunks = chunks
        corpus = [
            _tokenize(f"{c.symbol_name} {c.symbol_path} {c.docstring or ''}")
            for c in chunks
        ]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, n_results: int = 10) -> list[dict]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked[:n_results]:
            if scores[idx] <= 0:
                continue
            c = self._chunks[idx]
            results.append({
                "id": c.chunk_id,
                "code": c.code,
                "metadata": c.to_metadata(),
                "bm25_score": float(scores[idx]),
            })
        return results

    def exact_symbol_match(self, name: str) -> list[dict]:
        name_lower = name.lower()
        results = []
        for c in self._chunks:
            if c.symbol_name.lower() == name_lower or c.symbol_path.lower().endswith(f".{name_lower}"):
                results.append({"id": c.chunk_id, "code": c.code, "metadata": c.to_metadata()})
        return results
