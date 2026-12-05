"""
Change Impact Analyzer (Phase 2).

Traces direct callers/importers, multi-hop indirect dependencies, and
heuristic potential risks when a file, class, or function is modified.
Clearly distinguishes verified static AST/import dependencies from predicted risks.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from src.parsing.chunker import CodeChunk


def _module_of_file(file_path: str) -> str:
    norm = file_path.replace("\\", "/")
    return norm.rsplit("/", 1)[0] if "/" in norm else "(root)"


def _chunk_ref(chunk: CodeChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "symbol_name": chunk.symbol_name,
        "symbol_path": chunk.symbol_path,
        "file_path": chunk.file_path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "node_type": chunk.node_type,
        "language": chunk.language,
    }


def analyze_change_impact(
    chunks: list[CodeChunk],
    graph: dict[str, Any],
    target: str,
    max_depth: int = 4,
) -> dict[str, Any]:
    """
    Analyze potential impact of modifying `target` (file_path, symbol_path, or chunk_id).
    Returns a structured impact report separating Direct, Indirect, and Potential impacts.
    """
    norm_target = target.strip().replace("\\", "/")
    by_id: dict[str, CodeChunk] = {c.chunk_id: c for c in chunks}
    by_symbol: dict[str, CodeChunk] = {c.symbol_path: c for c in chunks if c.node_type != "module_preamble"}
    by_file: dict[str, list[CodeChunk]] = defaultdict(list)
    for c in chunks:
        by_file[c.file_path].append(c)

    # Resolve target into target chunks + target files
    target_chunks: list[CodeChunk] = []
    target_files: set[str] = set()
    target_kind = "symbol"

    if norm_target in by_id:
        tc = by_id[norm_target]
        target_chunks = [tc]
        target_files.add(tc.file_path)
        target_kind = "file" if tc.node_type == "module_preamble" else "symbol"
    elif norm_target in by_file:
        target_kind = "file"
        target_files.add(norm_target)
        target_chunks = [c for c in by_file[norm_target] if c.node_type != "module_preamble"]
        if not target_chunks:
            target_chunks = list(by_file[norm_target])
    elif norm_target in by_symbol:
        tc = by_symbol[norm_target]
        target_chunks = [tc]
        target_files.add(tc.file_path)
        if "class" in tc.node_type:
            target_kind = "class"
            # Include class methods as part of the modified class surface
            for c in chunks:
                if c.parent_class == tc.symbol_name and c.file_path == tc.file_path and c.chunk_id != tc.chunk_id:
                    target_chunks.append(c)
    else:
        # Match by bare symbol name or file suffix
        matched = [
            c for c in chunks
            if c.node_type != "module_preamble"
            and (c.symbol_name == norm_target or c.symbol_path.endswith(f".{norm_target}"))
        ]
        if matched:
            target_chunks = matched
            target_files = {c.file_path for c in matched}
        else:
            file_matches = [fp for fp in by_file if fp.endswith(f"/{norm_target}") or fp == norm_target]
            if file_matches:
                target_kind = "file"
                target_files = set(file_matches)
                for fp in file_matches:
                    target_chunks.extend(c for c in by_file[fp] if c.node_type != "module_preamble")

    if not target_chunks and not target_files:
        raise ValueError(f"Target '{target}' was not found in the indexed repository.")

    target_symbol_set = {c.symbol_path for c in target_chunks if c.node_type != "module_preamble"}
    target_id_set = {c.chunk_id for c in target_chunks}

    # Build adjacency maps from graph edges (preserving confidence)
    reverse_calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    forward_calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reverse_imports: dict[str, set[str]] = defaultdict(set)
    subclasses_of: dict[str, list[str]] = defaultdict(list)

    for edge in graph.get("edges", []):
        etype = edge.get("type")
        if etype == "calls":
            src_sym = edge.get("source_symbol", "")
            tgt_sym = edge.get("target_symbol", "")
            conf = edge.get("confidence", "verified")
            reverse_calls[tgt_sym].append({"symbol": src_sym, "confidence": conf})
            forward_calls[src_sym].append({"symbol": tgt_sym, "confidence": conf})
        elif etype == "imports":
            src_file = edge.get("source_file", "")
            tgt_file = edge.get("target_file", "")
            if src_file and tgt_file:
                reverse_imports[tgt_file].add(src_file)
        elif etype == "inherits":
            src_sym = edge.get("source_symbol", "")
            tgt_sym = edge.get("target_symbol", "")
            if src_sym and tgt_sym:
                subclasses_of[tgt_sym].append(src_sym)

    direct_impacts: list[dict[str, Any]] = []
    indirect_impacts: list[dict[str, Any]] = []
    potential_impacts: list[dict[str, Any]] = []

    seen_direct: set[str] = set()
    seen_indirect: set[str] = set()
    seen_potential: set[str] = set()

    # 1. Direct Callers & Subclasses
    bfs_queue: deque[tuple[str, list[str], int]] = deque()
    for t_sym in sorted(target_symbol_set):
        for caller_info in reverse_calls.get(t_sym, []):
            caller_sym = caller_info["symbol"]
            conf = caller_info["confidence"]
            if caller_sym in target_symbol_set:
                continue
            caller_chunk = by_symbol.get(caller_sym)
            if not caller_chunk:
                continue

            if conf == "ambiguous":
                if caller_sym not in seen_potential:
                    seen_potential.add(caller_sym)
                    potential_impacts.append({
                        **_chunk_ref(caller_chunk),
                        "impact_level": "Potential",
                        "verification": "predicted_risk",
                        "relationship": "ambiguous_call_match",
                        "depth": 1,
                        "chain": [t_sym, caller_sym],
                        "reason": (
                            f"Calls bare identifier matching '{t_sym}' without resolved import; "
                            "may invoke a different symbol with the same name."
                        ),
                    })
                continue

            if caller_sym not in seen_direct:
                seen_direct.add(caller_sym)
                direct_impacts.append({
                    **_chunk_ref(caller_chunk),
                    "impact_level": "Direct",
                    "verification": "verified_dependency",
                    "relationship": "direct_caller",
                    "depth": 1,
                    "chain": [t_sym, caller_sym],
                    "reason": f"Directly calls `{t_sym}` at {caller_chunk.file_path}:{caller_chunk.start_line}-{caller_chunk.end_line}.",
                })
                bfs_queue.append((caller_sym, [t_sym, caller_sym], 1))

        for sub_sym in subclasses_of.get(t_sym, []):
            sub_chunk = by_symbol.get(sub_sym)
            if sub_chunk and sub_sym not in seen_direct:
                seen_direct.add(sub_sym)
                direct_impacts.append({
                    **_chunk_ref(sub_chunk),
                    "impact_level": "Direct",
                    "verification": "verified_dependency",
                    "relationship": "subclass",
                    "depth": 1,
                    "chain": [t_sym, sub_sym],
                    "reason": f"Class `{sub_sym}` directly inherits from `{t_sym}`.",
                })
                bfs_queue.append((sub_sym, [t_sym, sub_sym], 1))

    # 2. Direct file importers
    file_queue: deque[tuple[str, list[str], int]] = deque()
    seen_files_direct: set[str] = set()
    for tf in sorted(target_files):
        for imp_file in sorted(reverse_imports.get(tf, set())):
            if imp_file in target_files:
                continue
            seen_files_direct.add(imp_file)
            file_queue.append((imp_file, [tf, imp_file], 1))
            # If no specific function in imp_file already flagged as direct caller, record file import impact
            imp_chunks = by_file.get(imp_file, [])
            first_line = imp_chunks[0].start_line if imp_chunks else 1
            last_line = max((c.end_line for c in imp_chunks), default=1)
            key = f"file:{imp_file}"
            if key not in seen_direct and not any(d["file_path"] == imp_file for d in direct_impacts):
                seen_direct.add(key)
                direct_impacts.append({
                    "chunk_id": key,
                    "symbol_name": imp_file.split("/")[-1],
                    "symbol_path": imp_file,
                    "file_path": imp_file,
                    "start_line": first_line,
                    "end_line": last_line,
                    "node_type": "module_import",
                    "language": imp_chunks[0].language if imp_chunks else "",
                    "impact_level": "Direct",
                    "verification": "verified_dependency",
                    "relationship": "imports_target_file",
                    "depth": 1,
                    "chain": [tf, imp_file],
                    "reason": f"Module `{imp_file}` directly imports `{tf}`.",
                })

    # 3. Indirect (multi-hop) callers via BFS
    while bfs_queue:
        curr_sym, chain, depth = bfs_queue.popleft()
        if depth >= max_depth:
            continue
        for caller_info in reverse_calls.get(curr_sym, []):
            next_sym = caller_info["symbol"]
            conf = caller_info["confidence"]
            if next_sym in target_symbol_set or next_sym in seen_direct or next_sym in seen_indirect:
                continue
            next_chunk = by_symbol.get(next_sym)
            if not next_chunk:
                continue

            new_chain = chain + [next_sym]
            if conf == "ambiguous":
                if next_sym not in seen_potential:
                    seen_potential.add(next_sym)
                    potential_impacts.append({
                        **_chunk_ref(next_chunk),
                        "impact_level": "Potential",
                        "verification": "predicted_risk",
                        "relationship": "transitive_ambiguous_call",
                        "depth": depth + 1,
                        "chain": new_chain,
                        "reason": f"May transitively depend on `{chain[0]}` via `{curr_sym}` (ambiguous call resolution).",
                    })
                continue

            seen_indirect.add(next_sym)
            indirect_impacts.append({
                **_chunk_ref(next_chunk),
                "impact_level": "Indirect",
                "verification": "verified_dependency",
                "relationship": "transitive_caller",
                "depth": depth + 1,
                "chain": new_chain,
                "reason": f"Transitively calls target through `{' -> '.join(reversed(new_chain))}`.",
            })
            bfs_queue.append((next_sym, new_chain, depth + 1))

    # Indirect file importers
    seen_files_indirect: set[str] = set()
    while file_queue:
        curr_file, fchain, depth = file_queue.popleft()
        if depth >= max_depth:
            continue
        for next_file in sorted(reverse_imports.get(curr_file, set())):
            if next_file in target_files or next_file in seen_files_direct or next_file in seen_files_indirect:
                continue
            seen_files_indirect.add(next_file)
            new_fchain = fchain + [next_file]
            file_queue.append((next_file, new_fchain, depth + 1))
            key = f"file:{next_file}"
            if not any(i["file_path"] == next_file for i in indirect_impacts) and not any(d["file_path"] == next_file for d in direct_impacts):
                imp_chunks = by_file.get(next_file, [])
                indirect_impacts.append({
                    "chunk_id": key,
                    "symbol_name": next_file.split("/")[-1],
                    "symbol_path": next_file,
                    "file_path": next_file,
                    "start_line": 1,
                    "end_line": max((c.end_line for c in imp_chunks), default=1),
                    "node_type": "module_import",
                    "language": imp_chunks[0].language if imp_chunks else "",
                    "impact_level": "Indirect",
                    "verification": "verified_dependency",
                    "relationship": "transitive_import",
                    "depth": depth + 1,
                    "chain": new_fchain,
                    "reason": f"Transitively imports `{fchain[0]}` via `{' <- '.join(new_fchain)}`.",
                })

    # 4. Potential / Predicted Risks: sibling symbols in same class/file, test references
    for c in chunks:
        if c.node_type == "module_preamble" or c.chunk_id in target_id_set:
            continue
        if c.symbol_path in seen_direct or c.symbol_path in seen_indirect or c.symbol_path in seen_potential:
            continue

        # Sibling methods in the same file/class that share state or module scope
        if c.file_path in target_files:
            seen_potential.add(c.symbol_path)
            potential_impacts.append({
                **_chunk_ref(c),
                "impact_level": "Potential",
                "verification": "predicted_risk",
                "relationship": "same_file_co_resident",
                "depth": 1,
                "chain": [target, c.symbol_path],
                "reason": (
                    f"Defined in the same file `{c.file_path}`; may share module globals, "
                    "constants, or class state with the modified code."
                ),
            })
            continue

        # Test files mentioning target symbol name
        fp_lower = c.file_path.lower()
        is_test = "test" in fp_lower.split("/")[-1] or "/tests/" in f"/{fp_lower}"
        if is_test and any(ts.split(".")[-1] in c.code for ts in target_symbol_set):
            seen_potential.add(c.symbol_path)
            potential_impacts.append({
                **_chunk_ref(c),
                "impact_level": "Potential",
                "verification": "predicted_risk",
                "relationship": "test_reference",
                "depth": 1,
                "chain": [target, c.symbol_path],
                "reason": f"Test `{c.symbol_path}` references modified symbol name and may need re-running or updating.",
            })

    # Outgoing dependencies of the target (what the target itself depends on)
    outgoing_dependencies: list[dict[str, Any]] = []
    seen_out: set[str] = set()
    for t_sym in sorted(target_symbol_set):
        for callee_info in forward_calls.get(t_sym, []):
            callee_sym = callee_info["symbol"]
            if callee_sym in target_symbol_set or callee_sym in seen_out:
                continue
            callee_chunk = by_symbol.get(callee_sym)
            if callee_chunk:
                seen_out.add(callee_sym)
                outgoing_dependencies.append({
                    **_chunk_ref(callee_chunk),
                    "confidence": callee_info["confidence"],
                    "relationship": "called_by_target",
                })

    affected_modules_map: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"module": "", "direct": 0, "indirect": 0, "potential": 0, "files": set()}
    )
    for item in direct_impacts + indirect_impacts + potential_impacts:
        mod = _module_of_file(item["file_path"])
        bucket = affected_modules_map[mod]
        bucket["module"] = mod
        bucket["files"].add(item["file_path"])
        lvl = item["impact_level"].lower()
        if lvl in ("direct", "indirect", "potential"):
            bucket[lvl] += 1

    affected_modules = [
        {
            "module": m["module"],
            "direct": m["direct"],
            "indirect": m["indirect"],
            "potential": m["potential"],
            "files": sorted(m["files"]),
        }
        for m in sorted(affected_modules_map.values(), key=lambda x: (x["direct"], x["indirect"], x["potential"]), reverse=True)
    ]

    # Build human-readable Markdown report (explicitly distinguishing verified vs predicted)
    md_lines = [
        f"# Change Impact Report: `{target}`",
        "",
        f"- **Target Kind**: {target_kind}",
        f"- **Target Files**: {', '.join(sorted(target_files))}",
        f"- **Verified Direct Impacts**: {len(direct_impacts)}",
        f"- **Verified Indirect Impacts**: {len(indirect_impacts)}",
        f"- **Predicted Potential Risks**: {len(potential_impacts)}",
        "",
        "> **Note on Accuracy**: Direct and Indirect impacts are derived from static Tree-sitter AST call and import analysis. "
        "Potential impacts are heuristic predictions (shared file scope, ambiguous symbol names, or test references) and do not guarantee breakage.",
        "",
    ]
    for title, items in (
        ("## Direct Impacts (Verified Dependencies)", direct_impacts),
        ("## Indirect Impacts (Transitive Dependencies)", indirect_impacts),
        ("## Potential Risks (Predicted / Heuristic)", potential_impacts),
    ):
        md_lines.append(title)
        if not items:
            md_lines.append("- None detected.")
        else:
            for it in items:
                md_lines.append(
                    f"- **`{it['symbol_path']}`** (`{it['file_path']}:{it['start_line']}-{it['end_line']}`) "
                    f"[{it['relationship']}] — {it['reason']}"
                )
        md_lines.append("")

    return {
        "target": target,
        "target_kind": target_kind,
        "target_files": sorted(target_files),
        "target_symbols": [_chunk_ref(c) for c in target_chunks],
        "summary": {
            "direct_count": len(direct_impacts),
            "indirect_count": len(indirect_impacts),
            "potential_count": len(potential_impacts),
            "affected_module_count": len(affected_modules),
            "outgoing_dependency_count": len(outgoing_dependencies),
        },
        "direct_impacts": direct_impacts,
        "indirect_impacts": indirect_impacts,
        "potential_impacts": potential_impacts,
        "affected_modules": affected_modules,
        "outgoing_dependencies": outgoing_dependencies,
        "report_markdown": "\n".join(md_lines),
    }
