"""
Automatic Architecture Generator (Phase 8).

Analyses indexed modules, imports, classes, important functions, and entry
points to generate:
  - Mermaid architecture flowchart (`flowchart TD`)
  - Mermaid class diagram (`classDiagram`)
  - Mermaid execution flow diagram (`sequenceDiagram`)
  - Execution flow explanation grounded in actual call chains
  - Exportable Markdown architecture documentation
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any

from src.parsing.chunker import CodeChunk


def _module_name(file_path: str) -> str:
    norm = file_path.replace("\\", "/")
    if "/" not in norm:
        return "(root)"
    parts = norm.split("/")
    # Group by top 2 directory segments (e.g., src/parsing, auth, api)
    if parts[0] == "src" and len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _mermaid_id(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", label)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"m_{cleaned}"
    return cleaned


def _detect_entry_points(chunks: list[CodeChunk]) -> list[CodeChunk]:
    """Identify likely application entry points (API routes, main functions, middleware)."""
    entries: list[CodeChunk] = []
    for c in chunks:
        if c.node_type == "module_preamble":
            continue
        code_lower = c.code.lower()
        if (
            c.symbol_name in ("main", "run_indexing_job", "auth_required")
            or "@app." in code_lower
            or "@router." in code_lower
            or c.symbol_name.startswith(("api_", "cmd_", "handle_", "serve"))
            or (not c.called_by and len(c.calls) >= 1 and "test" not in c.file_path.lower())
        ):
            entries.append(c)
    return sorted(entries, key=lambda c: len(c.calls), reverse=True)[:8]


def generate_architecture(
    chunks: list[CodeChunk],
    graph: dict[str, Any],
    repo_name: str = "Repository",
    use_llm: bool = False,
    model: str = "claude-sonnet-4-6",
) -> dict[str, Any]:
    """Generate module inventory, Mermaid diagrams, execution flow narrative, and exportable Markdown."""
    file_imports: dict[str, list[str]] = graph.get("file_imports", {})
    by_module: dict[str, list[CodeChunk]] = defaultdict(list)
    files_by_module: dict[str, set[str]] = defaultdict(set)

    for c in chunks:
        mod = _module_name(c.file_path)
        by_module[mod].append(c)
        files_by_module[mod].add(c.file_path)

    # Module-to-module edges
    module_edges: dict[tuple[str, str], int] = defaultdict(int)
    for src_file, targets in file_imports.items():
        src_mod = _module_name(src_file)
        for tgt_file in targets:
            tgt_mod = _module_name(tgt_file)
            if src_mod != tgt_mod:
                module_edges[(src_mod, tgt_mod)] += 1

    # Also aggregate cross-module calls
    symbol_to_chunk = {c.symbol_path: c for c in chunks if c.node_type != "module_preamble"}
    for c in chunks:
        if c.node_type == "module_preamble":
            continue
        src_mod = _module_name(c.file_path)
        for callee in c.calls:
            tgt_c = symbol_to_chunk.get(callee)
            if tgt_c:
                tgt_mod = _module_name(tgt_c.file_path)
                if src_mod != tgt_mod:
                    module_edges[(src_mod, tgt_mod)] += 1

    modules_summary: list[dict[str, Any]] = []
    for mod in sorted(by_module):
        mchunks = by_module[mod]
        classes = [c.symbol_path for c in mchunks if "class" in c.node_type or "interface" in c.node_type]
        key_funcs = sorted(
            [c for c in mchunks if c.node_type != "module_preamble" and "class" not in c.node_type],
            key=lambda c: (len(c.calls) + len(c.called_by), c.complexity),
            reverse=True,
        )[:6]
        modules_summary.append({
            "module": mod,
            "files": sorted(files_by_module[mod]),
            "file_count": len(files_by_module[mod]),
            "classes": sorted(set(classes)),
            "key_functions": [
                {
                    "symbol_path": f.symbol_path,
                    "file_path": f.file_path,
                    "start_line": f.start_line,
                    "end_line": f.end_line,
                    "calls": f.calls,
                    "called_by": f.called_by,
                }
                for f in key_funcs
            ],
            "depends_on": sorted({tgt for (src, tgt) in module_edges if src == mod}),
            "used_by": sorted({src for (src, tgt) in module_edges if tgt == mod}),
        })

    # 1. Mermaid System Flowchart
    flow_lines = ["flowchart TD"]
    for m in modules_summary:
        mid = _mermaid_id(m["module"])
        label = f'{m["module"]} ({m["file_count"]} files)'
        flow_lines.append(f'    {mid}["{label}"]')
    if module_edges:
        for (src, tgt), weight in sorted(module_edges.items()):
            flow_lines.append(f"    {_mermaid_id(src)} -->|{weight} refs| {_mermaid_id(tgt)}")
    elif len(modules_summary) == 1:
        # Single module: show file-level relationships
        flow_lines = ["flowchart TD"]
        all_files = sorted({c.file_path for c in chunks})
        for fp in all_files:
            flow_lines.append(f'    {_mermaid_id(fp)}["{fp}"]')
        for src_f, tgts in sorted(file_imports.items()):
            for tgt_f in tgts:
                flow_lines.append(f"    {_mermaid_id(src_f)} --> {_mermaid_id(tgt_f)}")

    system_mermaid = "\n".join(flow_lines)

    # 2. Mermaid Class Diagram
    class_chunks = [c for c in chunks if "class" in c.node_type or "interface" in c.node_type]
    class_lines = ["classDiagram"]
    if class_chunks:
        for cls in class_chunks[:20]:
            cid = _mermaid_id(cls.symbol_name)
            class_lines.append(f"    class {cid} {{")
            methods = [
                c for c in chunks
                if c.parent_class == cls.symbol_name and c.file_path == cls.file_path and c.chunk_id != cls.chunk_id
            ]
            for meth in methods[:10]:
                class_lines.append(f"        +{meth.symbol_name}()")
            class_lines.append("    }")
            for base in cls.base_classes:
                class_lines.append(f"    {_mermaid_id(base)} <|-- {cid}")
    else:
        class_lines.append("    class NoClassesDetected")
    class_mermaid = "\n".join(class_lines)

    # 3. Mermaid Execution Sequence Diagram from entry points
    entry_points = _detect_entry_points(chunks)
    seq_lines = ["sequenceDiagram"]
    execution_steps: list[str] = []
    if entry_points:
        seq_lines.append("    actor DeveloperOrClient")
        seen_seq_edges: set[tuple[str, str]] = set()
        for ep in entry_points[:4]:
            ep_id = _mermaid_id(ep.symbol_path)
            seq_lines.append(f"    DeveloperOrClient->>+{ep_id}: {ep.symbol_path}()")
            execution_steps.append(
                f"Entry point `{ep.symbol_path}` (`{ep.file_path}:{ep.start_line}-{ep.end_line}`) "
                + (f"invokes {', '.join(f'`{x}`' for x in ep.calls[:5])}." if ep.calls else "handles request directly.")
            )
            # 2-hop call trace
            for callee in ep.calls[:4]:
                callee_id = _mermaid_id(callee)
                if (ep_id, callee_id) not in seen_seq_edges:
                    seen_seq_edges.add((ep_id, callee_id))
                    seq_lines.append(f"    {ep_id}->>+{callee_id}: {callee}()")
                    callee_chunk = symbol_to_chunk.get(callee)
                    if callee_chunk:
                        for sub_callee in callee_chunk.calls[:3]:
                            sub_id = _mermaid_id(sub_callee)
                            if (callee_id, sub_id) not in seen_seq_edges:
                                seen_seq_edges.add((callee_id, sub_id))
                                seq_lines.append(f"    {callee_id}->>{sub_id}: {sub_callee}()")
                    seq_lines.append(f"    {callee_id}-->>-{ep_id}: return")
            seq_lines.append(f"    {ep_id}-->>-DeveloperOrClient: response")
    else:
        seq_lines.append("    Note over System: No explicit entry points detected")
        execution_steps.append("No explicit top-level entry points with outgoing calls were detected.")

    sequence_mermaid = "\n".join(seq_lines)

    # 4. Execution flow explanation
    flow_explanation_parts = [
        f"The `{repo_name}` codebase is organized into **{len(modules_summary)}** module(s) across **{sum(m['file_count'] for m in modules_summary)}** indexed source files.",
    ]
    if entry_points:
        flow_explanation_parts.append(
            "Detected primary entry points: " + ", ".join(f"`{e.symbol_path}` ({e.file_path}:{e.start_line})" for e in entry_points[:5]) + "."
        )
    flow_explanation_parts.extend(execution_steps)

    if use_llm and os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            client = anthropic.Anthropic()
            prompt_ctx = (
                f"Modules: {[{'module': m['module'], 'depends_on': m['depends_on'], 'classes': m['classes']} for m in modules_summary]}\n"
                f"Entry points: {[{'symbol': e.symbol_path, 'calls': e.calls} for e in entry_points]}"
            )
            resp = client.messages.create(
                model=model,
                max_tokens=700,
                system="Explain this software architecture concisely in plain engineering prose using only the supplied module & call data.",
                messages=[{"role": "user", "content": prompt_ctx}],
            )
            llm_summary = "".join(b.text for b in resp.content if hasattr(b, "text"))
            if llm_summary:
                flow_explanation_parts.append("\n**AI Architecture Summary**:\n" + llm_summary)
        except Exception:
            pass

    execution_flow_explanation = "\n\n".join(flow_explanation_parts)

    # 5. Exportable Markdown Documentation
    md = [
        f"# Architecture Documentation — {repo_name}",
        "",
        "## Overview",
        execution_flow_explanation,
        "",
        "## Module Dependency Diagram",
        "```mermaid",
        system_mermaid,
        "```",
        "",
        "## Class Diagram",
        "```mermaid",
        class_mermaid,
        "```",
        "",
        "## Execution Flow Sequence",
        "```mermaid",
        sequence_mermaid,
        "```",
        "",
        "## Module Breakdown",
    ]
    for m in modules_summary:
        md.append(f"### `{m['module']}` ({m['file_count']} files)")
        md.append(f"- **Files**: {', '.join(f'`{f}`' for f in m['files'])}")
        if m["classes"]:
            md.append(f"- **Classes**: {', '.join(f'`{c}`' for c in m['classes'])}")
        if m["depends_on"]:
            md.append(f"- **Depends On**: {', '.join(f'`{d}`' for d in m['depends_on'])}")
        if m["key_functions"]:
            md.append("- **Key Functions**: " + ", ".join(f"`{k['symbol_path']}` ({k['file_path']}:{k['start_line']})" for k in m["key_functions"]))
        md.append("")

    return {
        "repo_name": repo_name,
        "modules": modules_summary,
        "entry_points": [
            {
                "symbol_path": e.symbol_path,
                "file_path": e.file_path,
                "start_line": e.start_line,
                "end_line": e.end_line,
                "calls": e.calls,
            }
            for e in entry_points
        ],
        "diagrams": {
            "system_flowchart": system_mermaid,
            "class_diagram": class_mermaid,
            "execution_sequence": sequence_mermaid,
        },
        "execution_flow_explanation": execution_flow_explanation,
        "architecture_markdown": "\n".join(md),
    }
