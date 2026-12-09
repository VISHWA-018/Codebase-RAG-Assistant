"""
Structural chunker.

Walks a Tree-sitter AST and emits one chunk per logical code unit (function,
method, class, interface, etc.) instead of slicing files by character count.
Each chunk retains its symbol hierarchy, imports, base classes, parameters,
and branch complexity metadata.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

from tree_sitter_languages import get_parser

from src.parsing.language_registry import LanguageConfig, get_config, get_language_for_file

MAX_CHUNK_LINES = 200  # soft cap; oversized chunks get split at nested block boundaries


@dataclass
class CodeChunk:
    chunk_id: str
    repo: str
    file_path: str
    language: str
    node_type: str
    symbol_name: str
    symbol_path: str
    parent_class: str | None
    start_line: int
    end_line: int
    code: str
    docstring: str | None = None
    imports_used: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    called_by: list[str] = field(default_factory=list)
    base_classes: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)
    signature: str = ""
    complexity: int = 1

    def to_metadata(self) -> dict[str, Any]:
        """Metadata dict suitable for storing alongside the embedding vector.

        Vector DB metadata values must be flat scalars, so list fields are
        joined into comma-separated strings here.
        """
        return {
            "chunk_id": self.chunk_id,
            "repo": self.repo,
            "file_path": self.file_path,
            "language": self.language,
            "node_type": self.node_type,
            "symbol_name": self.symbol_name,
            "symbol_path": self.symbol_path,
            "parent_class": self.parent_class or "",
            "start_line": self.start_line,
            "end_line": self.end_line,
            "docstring": self.docstring or "",
            "imports_used": ",".join(self.imports_used),
            "calls": ",".join(self.calls),
            "called_by": ",".join(self.called_by),
            "base_classes": ",".join(self.base_classes),
            "parameters": ",".join(self.parameters),
            "signature": self.signature,
            "complexity": self.complexity,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full chunk safely to JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodeChunk":
        """Reconstruct a CodeChunk from a dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            repo=data["repo"],
            file_path=data["file_path"],
            language=data["language"],
            node_type=data["node_type"],
            symbol_name=data["symbol_name"],
            symbol_path=data["symbol_path"],
            parent_class=data.get("parent_class"),
            start_line=int(data["start_line"]),
            end_line=int(data["end_line"]),
            code=data["code"],
            docstring=data.get("docstring"),
            imports_used=list(data.get("imports_used") or []),
            calls=list(data.get("calls") or []),
            called_by=list(data.get("called_by") or []),
            base_classes=list(data.get("base_classes") or []),
            parameters=list(data.get("parameters") or []),
            signature=data.get("signature") or "",
            complexity=int(data.get("complexity") or 1),
        )

    def embedding_text(self) -> str:
        """Structured text passed to the embedding model (symbol + doc + code)."""
        parts = [f"[SYMBOL] {self.symbol_name}", f"[PATH] {self.symbol_path}"]
        if self.signature:
            parts.append(f"[SIG] {self.signature}")
        if self.docstring:
            parts.append(f"[DOC] {self.docstring}")
        parts.append(f"[CODE]\n{self.code}")
        return "\n".join(parts)


def _make_chunk_id(repo: str, file_path: str, symbol_path: str, start_line: int, end_line: int) -> str:
    raw = f"{repo}:{file_path}:{symbol_path}:{start_line}-{end_line}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _node_text(node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _is_chunkable_node(node, config: LanguageConfig) -> bool:
    """Filter out non-function lexical declarations in JS/TS (e.g., `const PORT = 8000`)."""
    if node.type not in config.chunk_node_types:
        return False
    if node.type == "lexical_declaration":
        for child in node.children:
            if child.type == "variable_declarator":
                val = child.child_by_field_name("value")
                if val is not None and val.type in ("arrow_function", "function_expression", "function", "generator_function"):
                    return True
        return False
    return True


def _extract_name(node, source: bytes, language: str = "") -> str:
    """Best-effort extraction of a node's identifier name across supported languages."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source)

    # decorated_definition wraps a function/class; recurse into its 'definition' field
    inner = node.child_by_field_name("definition")
    if inner is not None:
        return _extract_name(inner, source, language)

    # JS/TS: lexical_declaration -> variable_declarator -> name
    if node.type == "lexical_declaration":
        for child in node.children:
            if child.type == "variable_declarator":
                var_name = child.child_by_field_name("name")
                if var_name is not None:
                    return _node_text(var_name, source)

    # Go: type_declaration -> type_spec -> name
    if node.type == "type_declaration":
        for child in node.children:
            if child.type == "type_spec":
                spec_name = child.child_by_field_name("name")
                if spec_name is not None:
                    return _node_text(spec_name, source)

    return "<anonymous>"


def _extract_go_receiver_type(node, source: bytes) -> str | None:
    """For Go method_declaration, extract receiver struct/type name."""
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return None
    for child in receiver.children:
        if child.type == "parameter_declaration":
            type_node = child.child_by_field_name("type")
            if type_node is not None:
                return _node_text(type_node, source).lstrip("*").strip()
    return None


def _extract_base_classes(node, source: bytes, language: str) -> list[str]:
    """Extract inherited base classes or implemented interfaces if present."""
    bases: list[str] = []
    if language == "python" and node.type == "class_definition":
        sup = node.child_by_field_name("superclasses")
        if sup is not None:
            for ch in sup.children:
                if ch.type in ("identifier", "attribute"):
                    bases.append(_node_text(ch, source))
    elif language in ("javascript", "typescript") and node.type == "class_declaration":
        for ch in node.children:
            if ch.type == "class_heritage":
                for sub in ch.children:
                    if sub.type in ("identifier", "type_identifier", "member_expression"):
                        bases.append(_node_text(sub, source))
    elif language == "java" and node.type in ("class_declaration", "interface_declaration"):
        sup = node.child_by_field_name("superclass")
        if sup is not None:
            bases.append(_node_text(sup, source).replace("extends", "").strip())
        ifaces = node.child_by_field_name("interfaces")
        if ifaces is not None:
            text = _node_text(ifaces, source).replace("implements", "").strip()
            bases.extend(p.strip() for p in text.split(",") if p.strip())
    return [b for b in bases if b]


def _extract_parameters(node, source: bytes) -> list[str]:
    """Extract parameter names/annotations from function or method nodes."""
    target = node
    if node.type == "lexical_declaration":
        for ch in node.children:
            if ch.type == "variable_declarator":
                val = ch.child_by_field_name("value")
                if val is not None:
                    target = val
                    break
    params_node = target.child_by_field_name("parameters")
    if params_node is None:
        return []
    params: list[str] = []
    for ch in params_node.children:
        if ch.type in ("(", ")", ",", "comment"):
            continue
        text = _node_text(ch, source).strip()
        if text:
            params.append(text)
    return params


def _extract_signature(code: str) -> str:
    """Extract the first meaningful declaration line as a compact signature."""
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("@") or stripped.startswith("#") or stripped.startswith("//"):
            continue
        return stripped[:160]
    return ""


def _compute_complexity(node, config: LanguageConfig) -> int:
    """Approximate cyclomatic complexity by counting branch AST nodes inside `node`."""
    count = 1
    branch_types = set(config.branch_node_types)
    stack = [node]
    while stack:
        curr = stack.pop()
        if curr.type in branch_types:
            count += 1
        stack.extend(curr.children)
    return count


def _extract_docstring(node, source: bytes, config: LanguageConfig) -> str | None:
    """Grab a leading docstring/comment for a chunk, if present."""
    body = node.child_by_field_name("body")
    target = body if body is not None else node
    for child in target.children:
        if child.type in config.docstring_node_types:
            if child.type == "expression_statement":
                str_child = child.children[0] if child.children else None
                if str_child is None or str_child.type != "string":
                    break
            text = _node_text(child, source)
            return text.strip().strip('"\'/*# ').strip()
        if child.type not in ("comment", "line_comment", "block_comment"):
            break

    # For JS/TS/Go/Java, doc comments often appear as the preceding sibling
    prev = node.prev_named_sibling
    if prev is not None and prev.type in config.comment_node_types:
        if node.start_point[0] - prev.end_point[0] <= 2:
            return _node_text(prev, source).strip().lstrip("/*# ").rstrip("*/ ").strip()
    return None


def _extract_file_imports(root_node, source: bytes, config: LanguageConfig) -> list[str]:
    """Extract raw import statement lines from the file AST."""
    imports: list[str] = []
    import_types = set(config.import_node_types)
    if not import_types:
        return imports
    stack = [root_node]
    while stack:
        curr = stack.pop()
        if curr.type in import_types:
            text = " ".join(_node_text(curr, source).split())
            if text:
                imports.append(text)
            continue
        stack.extend(reversed(curr.children))
    return imports


def _split_oversized(node, source_lines: list[str]) -> list[tuple[int, int]]:
    """
    For a chunk-worthy node that exceeds MAX_CHUNK_LINES, split at its direct
    child block boundaries instead of an arbitrary character offset.
    """
    spans: list[tuple[int, int]] = []
    body = node.child_by_field_name("body") or node
    current_start: int | None = None
    for child in body.children:
        if current_start is None:
            current_start = child.start_point[0]
        span_lines = child.end_point[0] - current_start
        if span_lines >= MAX_CHUNK_LINES:
            spans.append((current_start, min(child.end_point[0], len(source_lines) - 1)))
            current_start = None
    if current_start is not None:
        spans.append((current_start, min(body.end_point[0], len(source_lines) - 1)))
    return spans or [(node.start_point[0], min(node.end_point[0], len(source_lines) - 1))]


def chunk_file(repo: str, file_path: str, source_code: str) -> list[CodeChunk]:
    """
    Parse a single file's source and return structural chunks.
    Returns an empty list for unsupported languages.
    """
    language = get_language_for_file(file_path)
    if language is None:
        return []

    config = get_config(language)
    parser = get_parser(language)
    source_bytes = source_code.encode("utf-8")
    source_lines = source_code.splitlines()
    tree = parser.parse(source_bytes)

    file_imports = _extract_file_imports(tree.root_node, source_bytes, config)
    chunks: list[CodeChunk] = []

    def walk(node, symbol_stack: list[str], parent_class: str | None) -> None:
        for child in node.children:
            if _is_chunkable_node(child, config):
                inner = child
                if child.type == "decorated_definition":
                    inner = child.child_by_field_name("definition") or child

                name = _extract_name(inner, source_bytes, language)
                effective_stack = list(symbol_stack)
                effective_parent = parent_class

                if language == "go" and inner.type == "method_declaration":
                    recv = _extract_go_receiver_type(inner, source_bytes)
                    if recv and not effective_stack:
                        effective_stack = [recv]
                        effective_parent = recv

                symbol_path = ".".join(effective_stack + [name])
                docstring = _extract_docstring(inner, source_bytes, config)
                base_classes = _extract_base_classes(inner, source_bytes, language)
                params = _extract_parameters(inner, source_bytes)
                complexity = _compute_complexity(inner, config)

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                num_lines = end_line - start_line + 1

                if num_lines > MAX_CHUNK_LINES:
                    for s, e in _split_oversized(inner, source_lines):
                        code_text = "\n".join(source_lines[s:e + 1])
                        chunks.append(
                            CodeChunk(
                                chunk_id=_make_chunk_id(repo, file_path, symbol_path, s + 1, e + 1),
                                repo=repo,
                                file_path=file_path,
                                language=language,
                                node_type=child.type,
                                symbol_name=name,
                                symbol_path=symbol_path,
                                parent_class=effective_parent,
                                start_line=s + 1,
                                end_line=e + 1,
                                code=code_text,
                                docstring=docstring if s <= inner.start_point[0] + 1 else None,
                                imports_used=list(file_imports),
                                base_classes=base_classes,
                                parameters=params,
                                signature=_extract_signature(code_text),
                                complexity=complexity,
                            )
                        )
                else:
                    code_text = _node_text(child, source_bytes)
                    chunks.append(
                        CodeChunk(
                            chunk_id=_make_chunk_id(repo, file_path, symbol_path, start_line, end_line),
                            repo=repo,
                            file_path=file_path,
                            language=language,
                            node_type=child.type,
                            symbol_name=name,
                            symbol_path=symbol_path,
                            parent_class=effective_parent,
                            start_line=start_line,
                            end_line=end_line,
                            code=code_text,
                            docstring=docstring,
                            imports_used=list(file_imports),
                            base_classes=base_classes,
                            parameters=params,
                            signature=_extract_signature(code_text),
                            complexity=complexity,
                        )
                    )

                is_class = child.type in config.class_node_types or (
                    child.type == "decorated_definition" and inner.type in config.class_node_types
                )
                if is_class:
                    walk(inner, effective_stack + [name], parent_class=name)
            else:
                walk(child, symbol_stack, parent_class)

    walk(tree.root_node, [], None)

    # Module-level preamble: imports and top-level statements not captured above.
    preamble_lines: list[str] = []
    preamble_end_line = 1
    for child in tree.root_node.children:
        if not _is_chunkable_node(child, config) and child.start_point[0] < 60:
            # Skip wrappers whose inner child is chunkable (e.g. export_statement)
            if any(_is_chunkable_node(sub, config) for sub in child.children):
                continue
            text = _node_text(child, source_bytes)
            if text.strip():
                preamble_lines.append(text)
                preamble_end_line = max(preamble_end_line, child.end_point[0] + 1)

    if preamble_lines:
        preamble_code = "\n".join(preamble_lines)
        chunks.insert(
            0,
            CodeChunk(
                chunk_id=_make_chunk_id(repo, file_path, f"__module__:{file_path}", 1, preamble_end_line),
                repo=repo,
                file_path=file_path,
                language=language,
                node_type="module_preamble",
                symbol_name=file_path,
                symbol_path=file_path,
                parent_class=None,
                start_line=1,
                end_line=preamble_end_line,
                code=preamble_code,
                imports_used=list(file_imports),
                signature=f"module {file_path}",
                complexity=1,
            ),
        )

    return chunks


DOC_CHUNK_LINES = 120


def chunk_doc_file(repo: str, file_path: str, source_code: str, language: str = "text") -> list[CodeChunk]:
    """Chunk a documentation or configuration file (.md, .txt, .json, .yaml, .yml) by line windows."""
    if not source_code or not source_code.strip():
        return []
    lines = source_code.splitlines()
    chunks: list[CodeChunk] = []
    for start_idx in range(0, len(lines), DOC_CHUNK_LINES):
        end_idx = min(len(lines), start_idx + DOC_CHUNK_LINES)
        block = "\n".join(lines[start_idx:end_idx])
        if not block.strip():
            continue
        s_line = start_idx + 1
        e_line = end_idx
        sym_path = f"{file_path}#L{s_line}-{e_line}" if len(lines) > DOC_CHUNK_LINES else file_path
        chunks.append(
            CodeChunk(
                chunk_id=_make_chunk_id(repo, file_path, f"__doc__:{sym_path}", s_line, e_line),
                repo=repo,
                file_path=file_path,
                language=language,
                node_type="documentation",
                symbol_name=file_path.split("/")[-1],
                symbol_path=sym_path,
                parent_class=None,
                start_line=s_line,
                end_line=e_line,
                code=block,
                signature=f"{language} {file_path}",
                complexity=1,
            )
        )
    return chunks
