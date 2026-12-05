"""
Duplicate & Similar Code Detection Engine (Phase 4).

Detects three complementary forms of code duplication across repository functions/methods:
  1. Exact duplicates      — normalized code hash (ignoring comments & blank whitespace)
  2. Structural similarity — Tree-sitter AST node-type + normalized identifier sequences
  3. Semantic similarity   — Cosine similarity of function embeddings

Filters out short boilerplate functions (< `min_lines`) and groups related clones
into clusters with similarity scores and exact file:line spans.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from collections import defaultdict
from typing import Any

from tree_sitter_languages import get_parser

from src.parsing.chunker import CodeChunk
from src.parsing.language_registry import get_config

_TRIVIAL_NAMES = {"__repr__", "__str__", "__len__", "__hash__", "__eq__"}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _extract_normalized_ast_tokens(chunk: CodeChunk) -> tuple[str, list[str]]:
    """
    Return:
      - normalized_code_hash: SHA-256 of comment-stripped, whitespace-normalized code
      - ast_tokens: sequence of AST node types & normalized leaf tokens for Type-2/3 clone comparison
    """
    try:
        config = get_config(chunk.language)
        parser = get_parser(chunk.language)
        src = chunk.code.encode("utf-8")
        tree = parser.parse(src)
    except Exception:
        norm = re.sub(r"\s+", " ", chunk.code).strip()
        return hashlib.sha256(norm.encode("utf-8")).hexdigest(), norm.split()

    comment_types = set(config.comment_node_types)
    string_types = set(config.string_node_types)

    stripped_parts: list[str] = []
    ast_tokens: list[str] = []

    def walk(node, is_root_func: bool = False) -> None:
        if node.type in comment_types:
            return
        # Skip Python docstring expression_statement at start of function body
        if (
            chunk.language == "python"
            and node.type == "expression_statement"
            and node.children
            and node.children[0].type == "string"
            and node.parent is not None
            and node.parent.type == "block"
            and node.parent.children
            and node.parent.children[0] == node
        ):
            return

        if not node.children:
            text = src[node.start_byte:node.end_byte].decode("utf-8", errors="replace").strip()
            if text:
                stripped_parts.append(text)
            if node.type == "identifier":
                ast_tokens.append("ID")
            elif node.type in ("integer", "float", "number"):
                ast_tokens.append("NUM")
            elif node.type in string_types:
                ast_tokens.append("STR")
            else:
                ast_tokens.append(node.type)
            return

        ast_tokens.append(node.type)
        for ch in node.children:
            walk(ch, is_root_func=False)

    walk(tree.root_node, is_root_func=True)

    # For exact hash, preserve identifier names (only ignore comments/docstrings/whitespace)
    exact_parts: list[str] = []

    def walk_exact(node) -> None:
        if node.type in comment_types:
            return
        if (
            chunk.language == "python"
            and node.type == "expression_statement"
            and node.children
            and node.children[0].type == "string"
            and node.parent is not None
            and node.parent.type == "block"
            and node.parent.children
            and node.parent.children[0] == node
        ):
            return
        if not node.children:
            t = src[node.start_byte:node.end_byte].decode("utf-8", errors="replace").strip()
            if t:
                exact_parts.append(t)
            return
        for ch in node.children:
            walk_exact(ch)

    walk_exact(tree.root_node)
    exact_norm = " ".join(exact_parts)
    exact_hash = hashlib.sha256(exact_norm.encode("utf-8")).hexdigest()
    return exact_hash, ast_tokens


def _is_candidate_function(chunk: CodeChunk, min_lines: int) -> bool:
    if chunk.node_type == "module_preamble":
        return False
    if "class" in chunk.node_type or "interface" in chunk.node_type or "type" in chunk.node_type:
        return False
    if chunk.symbol_name in _TRIVIAL_NAMES:
        return False
    line_count = chunk.end_line - chunk.start_line + 1
    if line_count < min_lines:
        return False
    # Filter trivial single-statement wrappers/getters
    non_empty = [ln.strip() for ln in chunk.code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(non_empty) < min_lines:
        return False
    return True


def detect_duplicate_code(
    chunks: list[CodeChunk],
    embeddings_by_id: dict[str, list[float]] | None = None,
    min_lines: int = 4,
    structural_threshold: float = 0.82,
    semantic_threshold: float = 0.86,
) -> dict[str, Any]:
    """
    Detect exact, structural (AST), and semantic code duplicates across chunks.
    Returns grouped duplicate clusters and pair details with file:line references.
    """
    candidates = [c for c in chunks if _is_candidate_function(c, min_lines)]
    n = len(candidates)
    if n < 2:
        return {
            "clusters": [],
            "pairs": [],
            "summary": {
                "analyzed_functions": n,
                "total_clusters": 0,
                "exact_clusters": 0,
                "structural_clusters": 0,
                "semantic_clusters": 0,
            },
        }

    hashes: list[str] = []
    ast_seqs: list[list[str]] = []
    for c in candidates:
        h, seq = _extract_normalized_ast_tokens(c)
        hashes.append(h)
        ast_seqs.append(seq)

    embeddings = embeddings_by_id or {}

    pairs: list[dict[str, Any]] = []
    # Union-Find for grouping related duplicate functions
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = candidates[i], candidates[j]
            # Skip overlapping spans within same symbol/file
            if ci.file_path == cj.file_path and ci.symbol_path == cj.symbol_path:
                continue

            dup_type: str | None = None
            score = 0.0

            if hashes[i] == hashes[j]:
                dup_type = "exact"
                score = 1.0
            else:
                # Structural AST similarity (only compare same language & comparable token length)
                si, sj = ast_seqs[i], ast_seqs[j]
                if ci.language == cj.language and si and sj:
                    len_ratio = min(len(si), len(sj)) / max(len(si), len(sj))
                    if len_ratio >= structural_threshold * 0.85:
                        seq_sim = difflib.SequenceMatcher(None, si, sj).ratio()
                        if seq_sim >= structural_threshold:
                            dup_type = "structural"
                            score = round(seq_sim, 4)

                # Semantic embedding similarity if not already caught as exact/structural
                if dup_type is None and ci.chunk_id in embeddings and cj.chunk_id in embeddings:
                    sem_sim = _cosine_similarity(embeddings[ci.chunk_id], embeddings[cj.chunk_id])
                    if sem_sim >= semantic_threshold:
                        dup_type = "semantic"
                        score = round(sem_sim, 4)

            if dup_type is not None:
                union(i, j)
                pairs.append({
                    "type": dup_type,
                    "similarity": score,
                    "a": {
                        "chunk_id": ci.chunk_id,
                        "symbol_path": ci.symbol_path,
                        "file_path": ci.file_path,
                        "start_line": ci.start_line,
                        "end_line": ci.end_line,
                        "language": ci.language,
                    },
                    "b": {
                        "chunk_id": cj.chunk_id,
                        "symbol_path": cj.symbol_path,
                        "file_path": cj.file_path,
                        "start_line": cj.start_line,
                        "end_line": cj.end_line,
                        "language": cj.language,
                    },
                })

    # Group clusters
    cluster_members: dict[int, set[int]] = defaultdict(set)
    cluster_pairs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        idx_a = next(idx for idx, c in enumerate(candidates) if c.chunk_id == p["a"]["chunk_id"])
        idx_b = next(idx for idx, c in enumerate(candidates) if c.chunk_id == p["b"]["chunk_id"])
        root = find(idx_a)
        cluster_members[root].add(idx_a)
        cluster_members[root].add(idx_b)
        cluster_pairs[root].append(p)

    clusters: list[dict[str, Any]] = []
    type_priority = {"exact": 3, "structural": 2, "semantic": 1}

    for cid_num, (root, member_indices) in enumerate(cluster_members.items(), start=1):
        c_pairs = cluster_pairs[root]
        dominant_type = max((p["type"] for p in c_pairs), key=lambda t: type_priority.get(t, 0))
        max_sim = max(p["similarity"] for p in c_pairs)
        avg_sim = round(sum(p["similarity"] for p in c_pairs) / len(c_pairs), 4)
        members = []
        for idx in sorted(member_indices):
            c = candidates[idx]
            members.append({
                "chunk_id": c.chunk_id,
                "symbol_name": c.symbol_name,
                "symbol_path": c.symbol_path,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "line_count": c.end_line - c.start_line + 1,
                "language": c.language,
                "code": c.code,
            })

        clusters.append({
            "cluster_id": f"dup-{cid_num}",
            "clone_type": dominant_type,
            "max_similarity": max_sim,
            "avg_similarity": avg_sim,
            "member_count": len(members),
            "files_involved": sorted({m["file_path"] for m in members}),
            "members": members,
        })

    clusters.sort(key=lambda cl: (type_priority.get(cl["clone_type"], 0), cl["max_similarity"], cl["member_count"]), reverse=True)
    pairs.sort(key=lambda p: p["similarity"], reverse=True)

    return {
        "clusters": clusters,
        "pairs": pairs,
        "summary": {
            "analyzed_functions": n,
            "total_clusters": len(clusters),
            "total_pairs": len(pairs),
            "exact_clusters": sum(1 for c in clusters if c["clone_type"] == "exact"),
            "structural_clusters": sum(1 for c in clusters if c["clone_type"] == "structural"),
            "semantic_clusters": sum(1 for c in clusters if c["clone_type"] == "semantic"),
        },
    }
