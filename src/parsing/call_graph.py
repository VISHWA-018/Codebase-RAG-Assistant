"""
AST-based static call-graph & dependency graph builder.

Uses Tree-sitter AST traversal (not raw regex over comments/strings) to extract:
  1. File-level import bindings (module -> local alias / imported symbols)
  2. Local variable type bindings (`var = ClassName(...)`)
  3. Call sites (`func()`, `self.method()`, `obj.method()`, `new ClassName()`)
  4. Class inheritance (`class Sub(Base):`)

Resolves calls using import bindings, class context (`self`/`this`), and local
assignments, annotating each edge with confidence (`verified` vs `ambiguous`)
so downstream Change Impact Analysis can distinguish verified dependencies from
predicted risks.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from tree_sitter_languages import get_parser

from src.parsing.chunker import CodeChunk
from src.parsing.language_registry import get_config


def _module_candidates_from_file(file_path: str) -> set[str]:
    """Generate module dotted/slash forms for a repository file path."""
    norm = file_path.replace("\\", "/")
    no_ext = norm.rsplit(".", 1)[0]
    parts = no_ext.split("/")
    candidates = {no_ext, ".".join(parts)}
    if parts[-1] == "__init__" and len(parts) > 1:
        candidates.add(".".join(parts[:-1]))
        candidates.add("/".join(parts[:-1]))
    # Also add suffix variants (e.g., src.auth.session -> auth.session)
    for i in range(1, len(parts)):
        candidates.add(".".join(parts[i:]))
        candidates.add("/".join(parts[i:]))
    return {c for c in candidates if c}


def _parse_python_import_bindings(import_lines: list[str]) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """
    Parse Python import statements into:
      - symbol_imports: local_name -> "module:symbol"
      - module_aliases: local_alias -> "module"
      - raw_modules: list of imported module strings
    """
    symbol_imports: dict[str, str] = {}
    module_aliases: dict[str, str] = {}
    raw_modules: list[str] = []

    for line in import_lines:
        clean = line.strip()
        m_from = re.match(r"^from\s+([.\w]+)\s+import\s+(.+)$", clean)
        if m_from:
            mod = m_from.group(1).lstrip(".")
            raw_modules.append(mod)
            targets = m_from.group(2).strip("() ")
            for part in targets.split(","):
                part = part.strip()
                if not part or part == "*":
                    continue
                if " as " in part:
                    orig, alias = [x.strip() for x in part.split(" as ", 1)]
                    symbol_imports[alias] = f"{mod}:{orig}"
                else:
                    symbol_imports[part] = f"{mod}:{part}"
            continue

        m_imp = re.match(r"^import\s+(.+)$", clean)
        if m_imp:
            for part in m_imp.group(1).split(","):
                part = part.strip()
                if not part:
                    continue
                if " as " in part:
                    mod, alias = [x.strip() for x in part.split(" as ", 1)]
                    module_aliases[alias] = mod
                    raw_modules.append(mod)
                else:
                    top = part.split(".")[0]
                    module_aliases[part] = part
                    module_aliases[top] = part
                    raw_modules.append(part)
    return symbol_imports, module_aliases, raw_modules


def _parse_js_import_bindings(import_lines: list[str]) -> tuple[dict[str, str], dict[str, str], list[str]]:
    symbol_imports: dict[str, str] = {}
    module_aliases: dict[str, str] = {}
    raw_modules: list[str] = []

    for line in import_lines:
        m = re.search(r"""from\s+['"]([^'"]+)['"]""", line)
        if not m:
            continue
        mod = m.group(1).lstrip("./")
        raw_modules.append(mod)
        named = re.search(r"\{([^}]+)\}", line)
        if named:
            for item in named.group(1).split(","):
                item = item.strip()
                if not item:
                    continue
                if " as " in item:
                    orig, alias = [x.strip() for x in item.split(" as ", 1)]
                    symbol_imports[alias] = f"{mod}:{orig}"
                else:
                    symbol_imports[item] = f"{mod}:{item}"
        ns = re.search(r"\*\s+as\s+(\w+)", line)
        if ns:
            module_aliases[ns.group(1)] = mod
        default_m = re.match(r"^import\s+(?:type\s+)?(\w+)\s+from\b", line.strip())
        if default_m:
            symbol_imports[default_m.group(1)] = f"{mod}:{default_m.group(1)}"
    return symbol_imports, module_aliases, raw_modules


def _parse_generic_import_bindings(import_lines: list[str], language: str) -> tuple[dict[str, str], dict[str, str], list[str]]:
    symbol_imports: dict[str, str] = {}
    module_aliases: dict[str, str] = {}
    raw_modules: list[str] = []
    if language == "go":
        for line in import_lines:
            for mod in re.findall(r'"([^"]+)"', line):
                raw_modules.append(mod)
                pkg = mod.split("/")[-1]
                module_aliases[pkg] = mod
    elif language == "java":
        for line in import_lines:
            m = re.match(r"^import\s+(?:static\s+)?([\w.*]+)\s*;", line.strip())
            if m:
                mod = m.group(1)
                raw_modules.append(mod)
                cls = mod.split(".")[-1]
                if cls != "*":
                    symbol_imports[cls] = f"{mod}:{cls}"
    return symbol_imports, module_aliases, raw_modules


def _extract_ast_calls_and_var_types(code: str, language: str) -> tuple[list[tuple[str | None, str]], dict[str, str]]:
    """
    Walk a chunk's AST to extract:
      - calls: list of (qualifier, callee_name) e.g. ("self", "validate") or (None, "helper")
      - var_types: local variable -> ClassName mappings from constructor assignments
    """
    try:
        config = get_config(language)
        parser = get_parser(language)
    except Exception:
        return [], {}

    source = code.encode("utf-8")
    tree = parser.parse(source)
    call_types = set(config.call_node_types)

    calls: list[tuple[str | None, str]] = []
    var_types: dict[str, str] = {}

    def txt(n) -> str:
        return source[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

    stack = [tree.root_node]
    while stack:
        node = stack.pop()

        # Track simple constructor assignments: x = ClassName(...) / const x = new ClassName(...)
        if node.type == "assignment":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if left is not None and right is not None and right.type in call_types:
                fn = right.child_by_field_name("function")
                if fn is not None:
                    fn_name = txt(fn).split(".")[-1]
                    if fn_name and fn_name[0].isupper():
                        var_types[txt(left)] = fn_name
        elif node.type == "variable_declarator":
            name_n = node.child_by_field_name("name")
            val_n = node.child_by_field_name("value")
            if name_n is not None and val_n is not None and val_n.type in call_types:
                ctor = val_n.child_by_field_name("constructor") or val_n.child_by_field_name("function")
                if ctor is not None:
                    ctor_name = txt(ctor).split(".")[-1]
                    if ctor_name and ctor_name[0].isupper():
                        var_types[txt(name_n)] = ctor_name

        if node.type in call_types:
            if language == "java" and node.type == "method_invocation":
                obj_n = node.child_by_field_name("object")
                name_n = node.child_by_field_name("name")
                if name_n is not None:
                    calls.append((txt(obj_n) if obj_n is not None else None, txt(name_n)))
            elif language == "java" and node.type == "object_creation_expression":
                type_n = node.child_by_field_name("type")
                if type_n is not None:
                    calls.append((None, txt(type_n)))
            elif node.type == "new_expression":
                ctor_n = node.child_by_field_name("constructor")
                if ctor_n is not None:
                    calls.append((None, txt(ctor_n).split(".")[-1]))
            else:
                fn_n = node.child_by_field_name("function")
                if fn_n is not None:
                    raw_fn = txt(fn_n).strip()
                    if "." in raw_fn:
                        qual, method = raw_fn.rsplit(".", 1)
                        calls.append((qual, method))
                    else:
                        calls.append((None, raw_fn))

        stack.extend(reversed(node.children))

    return calls, var_types


def build_dependency_graph(chunks: list[CodeChunk]) -> dict[str, Any]:
    """
    Build a full static dependency & call graph over `chunks`, mutating each
    chunk's `calls` and `called_by` fields in place and returning a structured
    graph dictionary `{nodes, edges, file_imports, stats}`.
    """
    # 1. Index symbols and files
    name_to_chunks: dict[str, list[CodeChunk]] = defaultdict(list)
    symbol_path_to_chunk: dict[str, CodeChunk] = {}
    file_to_chunks: dict[str, list[CodeChunk]] = defaultdict(list)
    module_to_files: dict[str, set[str]] = defaultdict(set)

    for c in chunks:
        name_to_chunks[c.symbol_name].append(c)
        symbol_path_to_chunk[c.symbol_path] = c
        file_to_chunks[c.file_path].append(c)
        for cand in _module_candidates_from_file(c.file_path):
            module_to_files[cand].add(c.file_path)

    # 2. Extract file-level import bindings and file-level var_types (from module_preamble)
    file_symbol_imports: dict[str, dict[str, str]] = {}
    file_module_aliases: dict[str, dict[str, str]] = {}
    file_import_edges: dict[str, list[str]] = defaultdict(list)
    file_var_types: dict[str, dict[str, str]] = defaultdict(dict)

    for file_path, fchunks in file_to_chunks.items():
        lang = fchunks[0].language
        import_lines = []
        seen_imp = set()
        for fc in fchunks:
            for imp in fc.imports_used:
                if imp not in seen_imp:
                    seen_imp.add(imp)
                    import_lines.append(imp)
            if fc.node_type == "module_preamble":
                _, mod_vars = _extract_ast_calls_and_var_types(fc.code, lang)
                file_var_types[file_path].update(mod_vars)

        if lang == "python":
            sym_imp, mod_alias, raw_mods = _parse_python_import_bindings(import_lines)
        elif lang in ("javascript", "typescript"):
            sym_imp, mod_alias, raw_mods = _parse_js_import_bindings(import_lines)
        else:
            sym_imp, mod_alias, raw_mods = _parse_generic_import_bindings(import_lines, lang)

        file_symbol_imports[file_path] = sym_imp
        file_module_aliases[file_path] = mod_alias

        resolved_files: set[str] = set()
        for mod in raw_mods:
            for target_file in module_to_files.get(mod, ()):
                if target_file != file_path:
                    resolved_files.add(target_file)
        file_import_edges[file_path] = sorted(resolved_files)

    # 3. Resolve AST call sites per chunk
    called_by: dict[str, set[str]] = defaultdict(set)
    call_edges: list[dict[str, Any]] = []
    seen_call_edge_keys: set[tuple[str, str]] = set()

    for c in chunks:
        c.imports_used = sorted(set(c.imports_used))
        if c.node_type in ("module_preamble", "documentation"):
            c.calls = []
            continue

        raw_calls, local_vars = _extract_ast_calls_and_var_types(c.code, c.language)
        combined_vars = {**file_var_types.get(c.file_path, {}), **local_vars}
        sym_imports = file_symbol_imports.get(c.file_path, {})
        mod_aliases = file_module_aliases.get(c.file_path, {})
        imported_files = set(file_import_edges.get(c.file_path, []))

        resolved_callees: list[str] = []

        for qualifier, callee_name in raw_calls:
            if not callee_name or callee_name == c.symbol_name:
                continue

            targets: list[tuple[str, str]] = []  # (symbol_path, confidence)

            # Case A: self.method() / this.method() -> look in current class or base classes
            if qualifier in ("self", "this", "cls") and c.parent_class:
                candidate_path = f"{c.parent_class}.{callee_name}"
                if candidate_path in symbol_path_to_chunk:
                    targets.append((candidate_path, "verified"))
                else:
                    # Check base classes of current class
                    parent_chunk = symbol_path_to_chunk.get(c.parent_class)
                    if parent_chunk:
                        for base in parent_chunk.base_classes:
                            base_path = f"{base}.{callee_name}"
                            if base_path in symbol_path_to_chunk:
                                targets.append((base_path, "verified"))

            # Case B: var.method() where var's class type was inferred from constructor assignment
            elif qualifier and qualifier in combined_vars:
                cls_name = combined_vars[qualifier]
                candidate_path = f"{cls_name}.{callee_name}"
                if candidate_path in symbol_path_to_chunk:
                    targets.append((candidate_path, "verified"))
                else:
                    # Fallback: check methods named callee_name in classes matching cls_name
                    for cand in name_to_chunks.get(callee_name, []):
                        if cand.parent_class == cls_name:
                            targets.append((cand.symbol_path, "verified"))

            # Case C: module_alias.func() where module_alias was imported
            elif qualifier and qualifier in mod_aliases:
                mod_name = mod_aliases[qualifier]
                mod_files = module_to_files.get(mod_name, set())
                for cand in name_to_chunks.get(callee_name, []):
                    if cand.file_path in mod_files:
                        targets.append((cand.symbol_path, "verified"))

            # Case D: ClassName.method() direct static/class call
            elif qualifier and f"{qualifier}.{callee_name}" in symbol_path_to_chunk:
                targets.append((f"{qualifier}.{callee_name}", "verified"))

            # Case E: Direct imported symbol (`from mod import func` -> `func()`)
            elif qualifier is None and callee_name in sym_imports:
                imp_mod, orig_sym = sym_imports[callee_name].split(":", 1)
                mod_files = module_to_files.get(imp_mod, set())
                for cand in name_to_chunks.get(orig_sym, []):
                    if cand.file_path in mod_files:
                        targets.append((cand.symbol_path, "verified"))

            # Case F: Same-file symbol or unique repo symbol or fallback
            if not targets:
                all_cands = [cand for cand in name_to_chunks.get(callee_name, []) if cand.symbol_path != c.symbol_path]
                same_file = [cand for cand in all_cands if cand.file_path == c.file_path]
                from_imported_files = [cand for cand in all_cands if cand.file_path in imported_files]

                if same_file:
                    for cand in same_file:
                        targets.append((cand.symbol_path, "verified"))
                elif from_imported_files:
                    conf = "verified" if len(from_imported_files) == 1 else "ambiguous"
                    for cand in from_imported_files:
                        targets.append((cand.symbol_path, conf))
                elif len(all_cands) == 1 and qualifier is None:
                    targets.append((all_cands[0].symbol_path, "verified"))
                elif all_cands:
                    # Multiple candidates across repo without clear import resolution -> mark ambiguous
                    for cand in all_cands:
                        if qualifier is None or cand.parent_class == qualifier or "." in cand.symbol_path:
                            targets.append((cand.symbol_path, "ambiguous"))

            for target_path, confidence in targets:
                if target_path == c.symbol_path:
                    continue
                resolved_callees.append(target_path)
                called_by[target_path].add(c.symbol_path)
                edge_key = (c.symbol_path, target_path)
                if edge_key not in seen_call_edge_keys:
                    seen_call_edge_keys.add(edge_key)
                    target_chunk = symbol_path_to_chunk.get(target_path)
                    call_edges.append({
                        "source": c.chunk_id,
                        "source_symbol": c.symbol_path,
                        "source_file": c.file_path,
                        "target": target_chunk.chunk_id if target_chunk else target_path,
                        "target_symbol": target_path,
                        "target_file": target_chunk.file_path if target_chunk else "",
                        "type": "calls",
                        "confidence": confidence,
                    })

        c.calls = sorted(set(resolved_callees))

    for c in chunks:
        c.called_by = sorted(called_by.get(c.symbol_path, set()))

    # 4. Build unified graph nodes & edges (files, classes, functions + imports/calls/contains/inherits)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = list(call_edges)
    seen_nodes: set[str] = set()

    for file_path, fchunks in sorted(file_to_chunks.items()):
        file_node_id = f"file:{file_path}"
        if file_node_id not in seen_nodes:
            seen_nodes.add(file_node_id)
            nodes.append({
                "id": file_node_id,
                "label": file_path.split("/")[-1],
                "full_name": file_path,
                "kind": "file",
                "file_path": file_path,
                "language": fchunks[0].language,
                "start_line": 1,
                "end_line": max(fc.end_line for fc in fchunks),
                "complexity": sum(fc.complexity for fc in fchunks if fc.node_type != "module_preamble"),
            })

        for target_file in file_import_edges.get(file_path, []):
            edges.append({
                "source": file_node_id,
                "source_symbol": file_path,
                "source_file": file_path,
                "target": f"file:{target_file}",
                "target_symbol": target_file,
                "target_file": target_file,
                "type": "imports",
                "confidence": "verified",
            })

    for c in chunks:
        if c.node_type in ("module_preamble", "documentation"):
            continue
        kind = "class" if "class" in c.node_type or "interface" in c.node_type or "type" in c.node_type else (
            "method" if c.parent_class else "function"
        )
        if c.chunk_id not in seen_nodes:
            seen_nodes.add(c.chunk_id)
            nodes.append({
                "id": c.chunk_id,
                "label": c.symbol_name,
                "full_name": c.symbol_path,
                "kind": kind,
                "file_path": c.file_path,
                "parent_class": c.parent_class,
                "language": c.language,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "complexity": c.complexity,
                "calls_count": len(c.calls),
                "called_by_count": len(c.called_by),
                "docstring": c.docstring or "",
                "signature": c.signature,
            })

        # Containment edge: file -> top-level symbol, or class -> method
        if c.parent_class and c.parent_class in symbol_path_to_chunk:
            parent_id = symbol_path_to_chunk[c.parent_class].chunk_id
        else:
            parent_id = f"file:{c.file_path}"
        edges.append({
            "source": parent_id,
            "source_symbol": c.parent_class or c.file_path,
            "source_file": c.file_path,
            "target": c.chunk_id,
            "target_symbol": c.symbol_path,
            "target_file": c.file_path,
            "type": "contains",
            "confidence": "verified",
        })

        # Inheritance edges
        for base in c.base_classes:
            base_chunk = symbol_path_to_chunk.get(base)
            if base_chunk:
                edges.append({
                    "source": c.chunk_id,
                    "source_symbol": c.symbol_path,
                    "source_file": c.file_path,
                    "target": base_chunk.chunk_id,
                    "target_symbol": base_chunk.symbol_path,
                    "target_file": base_chunk.file_path,
                    "type": "inherits",
                    "confidence": "verified",
                })

    return {
        "nodes": nodes,
        "edges": edges,
        "file_imports": dict(file_import_edges),
        "stats": {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "file_count": len(file_to_chunks),
            "symbol_count": sum(1 for n in nodes if n["kind"] != "file"),
            "call_edges": len(call_edges),
            "import_edges": sum(len(v) for v in file_import_edges.values()),
        },
    }


def build_call_graph(chunks: list[CodeChunk]) -> None:
    """Backward-compatible entry point that populates `calls` and `called_by` on chunks."""
    build_dependency_graph(chunks)
