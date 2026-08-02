"""
Lightweight query classification (Section 6.1 of the spec) — decides which
retrieval strategy to use before running any search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class QueryType(Enum):
    CONCEPTUAL = "conceptual"      # "where is auth handled"
    SYMBOL_LOOKUP = "symbol"       # "explain validate_session_token"
    MODULE_EXPLAIN = "module"      # "explain the logic in auth/session.py"
    DEPENDENCY = "dependency"      # "what calls SessionStore.get"


FILE_PATH_PATTERN = re.compile(r"[\w./-]+\.(py|js|jsx|ts|tsx|go|java)")
IDENTIFIER_PATTERN = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`|\b([A-Za-z_][A-Za-z0-9_]*\([A-Za-z0-9_,\s]*\))")
DEPENDENCY_KEYWORDS = ("calls", "called by", "who calls", "what calls", "depends on", "uses", "invokes")


@dataclass
class ClassifiedQuery:
    query_type: QueryType
    file_path: str | None = None
    symbol_name: str | None = None


def classify_query(query: str) -> ClassifiedQuery:
    lowered = query.lower()

    file_match = FILE_PATH_PATTERN.search(query)
    if file_match and not any(k in lowered for k in DEPENDENCY_KEYWORDS):
        return ClassifiedQuery(query_type=QueryType.MODULE_EXPLAIN, file_path=file_match.group(0))

    if any(k in lowered for k in DEPENDENCY_KEYWORDS):
        symbol = _extract_symbol_guess(query)
        return ClassifiedQuery(query_type=QueryType.DEPENDENCY, symbol_name=symbol)

    # Backtick-quoted or clearly-named identifiers signal a direct symbol lookup
    id_match = re.search(r"`([A-Za-z_][A-Za-z0-9_.]*)`", query)
    if id_match:
        return ClassifiedQuery(query_type=QueryType.SYMBOL_LOOKUP, symbol_name=id_match.group(1))

    call_match = re.search(r"\b([a-z_][A-Za-z0-9_]*)\s*\(", query)
    if call_match and any(w in lowered for w in ("explain", "what does", "how does")):
        return ClassifiedQuery(query_type=QueryType.SYMBOL_LOOKUP, symbol_name=call_match.group(1))

    return ClassifiedQuery(query_type=QueryType.CONCEPTUAL)


def _extract_symbol_guess(query: str) -> str | None:
    id_match = re.search(r"`([A-Za-z_][A-Za-z0-9_.]*)`", query)
    if id_match:
        return id_match.group(1)
    # fall back to the last CamelCase / snake_case-looking token in the query
    candidates = re.findall(r"\b[A-Za-z_][A-Za-z0-9_.]*\b", query)
    candidates = [c for c in candidates if "_" in c or any(ch.isupper() for ch in c[1:])]
    return candidates[-1] if candidates else None
