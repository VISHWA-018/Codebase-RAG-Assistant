"""
Symbol/keyword index (BM25) — complements semantic search by catching exact
identifier matches and file/code keyword occurrences that embeddings can under-weight.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.parsing.chunker import CodeChunk

TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _split_identifier(identifier: str) -> list[str]:
    """Split snake_case / camelCase identifiers into sub-tokens for better recall."""
    snake_parts = [p for p in identifier.replace("-", "_").split("_") if p]
    tokens: list[str] = []
    for part in snake_parts:
        camel_parts = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", part)
        tokens.extend(t.lower() for t in (camel_parts or [part]) if t)
    # Also keep full lowered identifier for exact token weight
    full = identifier.lower().strip("_")
    if full and full not in tokens:
        tokens.append(full)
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
            _tokenize(
                f"{c.symbol_name} {c.symbol_name} {c.symbol_path} {c.file_path} "
                f"{c.docstring or ''} {c.code[:800]}"
            )
            for c in chunks
        ]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, n_results: int = 10) -> list[dict]:
        if self._bm25 is None or not self._chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked[:n_results]:
            if scores[idx] <= 0:
                continue
            c = self._chunks[idx]
            results.append(
                {
                    "id": c.chunk_id,
                    "code": c.code,
                    "metadata": c.to_metadata(),
                    "bm25_score": float(scores[idx]),
                }
            )
        return results

    def exact_symbol_match(self, name: str) -> list[dict]:
        name_lower = name.lower().strip()
        results = []
        for c in self._chunks:
            sp_lower = c.symbol_path.lower()
            sn_lower = c.symbol_name.lower()
            if (
                sp_lower == name_lower
                or sn_lower == name_lower
                or sp_lower.endswith(f".{name_lower}")
            ):
                results.append({"id": c.chunk_id, "code": c.code, "metadata": c.to_metadata()})
        return results

    def find_by_file_suffix(self, file_query: str) -> list[dict]:
        """Match exact file_path or suffix (e.g. 'session.py' matches 'auth/session.py')."""
        norm = file_query.replace("\\", "/").strip().lower()
        matches = [
            {"id": c.chunk_id, "code": c.code, "metadata": c.to_metadata()}
            for c in self._chunks
            if c.file_path.lower() == norm or c.file_path.lower().endswith(f"/{norm}")
        ]
        return sorted(matches, key=lambda r: r["metadata"].get("start_line", 0))
