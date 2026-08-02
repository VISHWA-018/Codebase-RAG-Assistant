"""
Lightweight static call-graph pass.

This is intentionally not a full type-checker or import resolver — it's a
regex-based scan for identifier calls (`name(`) inside each chunk's code,
matched against the set of known symbol names in the repo. Good enough to
answer "what does X call" / "what calls X" without another embedding search,
which is the whole point (see Section 4 of the technical spec).
"""

from __future__ import annotations

import re
from collections import defaultdict

from src.parsing.chunker import CodeChunk

CALL_PATTERN = re.compile(r"(?<!def )(?<!class )(?<!function )\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def build_call_graph(chunks: list[CodeChunk]) -> None:
    """
    Mutates each chunk in place, populating `calls` (symbols this chunk's code
    references) and stashes `called_by` as a private attribute the retriever
    can read via `get_called_by`.
    """
    # Map bare function/method name -> list of symbol_paths that define it
    name_to_symbol_paths: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        name_to_symbol_paths[c.symbol_name].append(c.symbol_path)

    called_by: dict[str, set[str]] = defaultdict(set)

    for c in chunks:
        found_names = set(CALL_PATTERN.findall(c.code))
        # don't count a chunk calling its own definition site
        found_names.discard(c.symbol_name)
        callees: list[str] = []
        for name in found_names:
            for target_symbol_path in name_to_symbol_paths.get(name, []):
                if target_symbol_path == c.symbol_path:
                    continue
                callees.append(target_symbol_path)
                called_by[target_symbol_path].add(c.symbol_path)
        c.imports_used = sorted(set(c.imports_used))
        c.calls = sorted(set(callees))

    for c in chunks:
        c.called_by = sorted(called_by.get(c.symbol_path, set()))
