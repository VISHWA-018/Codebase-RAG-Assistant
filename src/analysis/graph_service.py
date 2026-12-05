"""
Dependency Graph query, filtering, neighborhood highlighting, and node inspection service (Phase 3).

Supports large repositories by allowing edge-type filtering, text search,
node-kind filtering, capped subgraph extraction, and neighborhood BFS
highlighting (direct + indirect dependencies).
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from src.parsing.chunker import CodeChunk


def query_dependency_graph(
    graph: dict[str, Any],
    chunks: list[CodeChunk],
    search: str = "",
    kinds: list[str] | None = None,
    edge_types: list[str] | None = None,
    focus_node_id: str | None = None,
    depth: int = 2,
    max_nodes: int = 250,
) -> dict[str, Any]:
    """Filter or extract a focused neighborhood subgraph for interactive UI rendering."""
    all_nodes: list[dict[str, Any]] = graph.get("nodes", [])
    all_edges: list[dict[str, Any]] = graph.get("edges", [])

    node_map = {n["id"]: n for n in all_nodes}
    allowed_edge_types = set(edge_types) if edge_types else {"calls", "imports", "inherits", "contains"}
    filtered_edges = [e for e in all_edges if e.get("type") in allowed_edge_types]

    direct_neighbor_ids: set[str] = set()
    indirect_neighbor_ids: set[str] = set()

    if focus_node_id and focus_node_id in node_map:
        # Build undirected adjacency over allowed_edge_types for neighborhood discovery
        adj: dict[str, set[str]] = defaultdict(set)
        for e in filtered_edges:
            s, t = e.get("source"), e.get("target")
            if s in node_map and t in node_map:
                adj[s].add(t)
                adj[t].add(s)

        visited: dict[str, int] = {focus_node_id: 0}
        q: deque[tuple[str, int]] = deque([(focus_node_id, 0)])
        while q:
            curr, d = q.popleft()
            if d >= depth:
                continue
            for nxt in adj.get(curr, set()):
                if nxt not in visited:
                    visited[nxt] = d + 1
                    q.append((nxt, d + 1))

        for nid, dist in visited.items():
            if dist == 1:
                direct_neighbor_ids.add(nid)
            elif dist >= 2:
                indirect_neighbor_ids.add(nid)

        candidate_nodes = [node_map[nid] for nid in visited if nid in node_map]
    else:
        candidate_nodes = list(all_nodes)

    if kinds:
        kind_set = set(kinds)
        candidate_nodes = [n for n in candidate_nodes if n.get("kind") in kind_set]

    if search.strip():
        q_lower = search.strip().lower()
        matched_ids = {
            n["id"]
            for n in candidate_nodes
            if q_lower in n.get("label", "").lower()
            or q_lower in n.get("full_name", "").lower()
            or q_lower in n.get("file_path", "").lower()
        }
        # Include 1-hop neighbors of matched nodes so search results show context
        expanded_ids = set(matched_ids)
        for e in filtered_edges:
            if e.get("source") in matched_ids:
                expanded_ids.add(e.get("target"))
            if e.get("target") in matched_ids:
                expanded_ids.add(e.get("source"))
        candidate_nodes = [n for n in candidate_nodes if n["id"] in expanded_ids]

    truncated = len(candidate_nodes) > max_nodes
    if truncated:
        # Prioritize focus node + highest degree/connectivity nodes
        candidate_nodes = sorted(
            candidate_nodes,
            key=lambda n: (
                1 if n["id"] == focus_node_id else 0,
                (n.get("calls_count", 0) + n.get("called_by_count", 0)),
            ),
            reverse=True,
        )[:max_nodes]

    kept_ids = {n["id"] for n in candidate_nodes}
    kept_edges = [
        e for e in filtered_edges
        if e.get("source") in kept_ids and e.get("target") in kept_ids
    ]

    # Attach caller/callee & source metadata for node inspection
    chunk_by_id = {c.chunk_id: c for c in chunks}
    enriched_nodes = []
    for n in candidate_nodes:
        item = dict(n)
        c = chunk_by_id.get(n["id"])
        if c:
            item["calls"] = c.calls
            item["called_by"] = c.called_by
        item["highlight"] = (
            "focus" if n["id"] == focus_node_id
            else "direct" if n["id"] in direct_neighbor_ids
            else "indirect" if n["id"] in indirect_neighbor_ids
            else "normal"
        )
        enriched_nodes.append(item)

    return {
        "nodes": enriched_nodes,
        "edges": kept_edges,
        "truncated": truncated,
        "total_graph_nodes": len(all_nodes),
        "total_graph_edges": len(all_edges),
        "direct_neighbors": sorted(direct_neighbor_ids),
        "indirect_neighbors": sorted(indirect_neighbor_ids),
    }


def inspect_graph_node(node_id: str, chunks: list[CodeChunk], graph: dict[str, Any]) -> dict[str, Any]:
    """Return full code, callers, callees, and file imports for a clicked graph node."""
    node = next((n for n in graph.get("nodes", []) if n["id"] == node_id), None)
    if node is None:
        raise ValueError(f"Graph node '{node_id}' not found")

    chunk = next((c for c in chunks if c.chunk_id == node_id), None)
    if chunk is not None:
        return {
            "node": node,
            "code": chunk.code,
            "docstring": chunk.docstring,
            "signature": chunk.signature,
            "parameters": chunk.parameters,
            "complexity": chunk.complexity,
            "calls": chunk.calls,
            "called_by": chunk.called_by,
            "imports_used": chunk.imports_used,
        }

    # File node
    file_path = node.get("file_path", "")
    file_chunks = sorted((c for c in chunks if c.file_path == file_path), key=lambda c: c.start_line)
    combined_code = "\n\n".join(c.code for c in file_chunks)
    imports_out = graph.get("file_imports", {}).get(file_path, [])
    imported_by = [
        src for src, targets in graph.get("file_imports", {}).items()
        if file_path in targets
    ]
    return {
        "node": node,
        "code": combined_code,
        "docstring": None,
        "signature": file_path,
        "parameters": [],
        "complexity": node.get("complexity", 1),
        "calls": imports_out,
        "called_by": imported_by,
        "imports_used": imports_out,
    }
