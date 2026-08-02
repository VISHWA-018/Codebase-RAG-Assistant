"""
Structural chunker.

Walks a Tree-sitter AST and emits one chunk per logical code unit (function,
method, class, etc.) instead of slicing files by character count. Each chunk
keeps its symbol hierarchy (module -> class -> function) so retrieval can
reason about where a piece of code lives.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from tree_sitter_languages import get_parser

from src.parsing.language_registry import get_config, get_language_for_file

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

    def to_metadata(self) -> dict:
        """Metadata dict suitable for storing alongside the embedding vector.

        Vector DB metadata values must be flat scalars, so list fields are
        joined into comma-separated strings here (and split back out on read).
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
            "calls": ",".join(self.calls),
            "called_by": ",".join(self.called_by),
        }

    def embedding_text(self) -> str:
        """Structured text passed to the embedding model (symbol + doc + code)."""
        parts = [f"[SYMBOL] {self.symbol_name}", f"[PATH] {self.symbol_path}"]
        if self.docstring:
            parts.append(f"[DOC] {self.docstring}")
        parts.append(f"[CODE]\n{self.code}")
        return "\n".join(parts)


def _make_chunk_id(repo: str, file_path: str, start_line: int, end_line: int) -> str:
    raw = f"{repo}:{file_path}:{start_line}-{end_line}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _extract_name(node, source: bytes) -> str:
    """Best-effort extraction of a node's identifier name."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="replace")
    # decorated_definition wraps a function/class; recurse into its 'definition' field
    inner = node.child_by_field_name("definition")
    if inner is not None:
        return _extract_name(inner, source)
    return "<anonymous>"


def _extract_docstring(node, source: bytes, config) -> str | None:
    """Grab a leading docstring/comment for a chunk, if present."""
    body = node.child_by_field_name("body")
    target = body if body is not None else node
    for child in target.children:
        if child.type in config.docstring_node_types:
            # Python docstrings are an expression_statement wrapping a `string`
            # node — reject expression_statements that wrap anything else
            # (e.g. `self.store = store`) so we don't mis-tag plain code as a docstring.
            if child.type == "expression_statement":
                str_child = child.children[0] if child.children else None
                if str_child is None or str_child.type != "string":
                    break
            text = source[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
            return text.strip().strip('"\'').strip()
        if child.type not in ("comment",):
            break
    return None


def _split_oversized(node, source: bytes) -> list[tuple[int, int]]:
    """
    For a chunk-worthy node that exceeds MAX_CHUNK_LINES, split at its direct
    child block boundaries instead of an arbitrary character offset, so each
    sub-chunk is still a syntactically meaningful unit.
    """
    spans: list[tuple[int, int]] = []
    body = node.child_by_field_name("body") or node
    current_start = None
    for child in body.children:
        if current_start is None:
            current_start = child.start_point[0]
        span_lines = child.end_point[0] - current_start
        if span_lines >= MAX_CHUNK_LINES:
            spans.append((current_start, child.end_point[0]))
            current_start = None
    if current_start is not None:
        spans.append((current_start, body.end_point[0]))
    return spans or [(node.start_point[0], node.end_point[0])]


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
    tree = parser.parse(source_bytes)

    chunks: list[CodeChunk] = []

    def walk(node, symbol_stack: list[str], parent_class: str | None):
        for child in node.children:
            if child.type in config.chunk_node_types:
                # unwrap decorated_definition to get the real inner node for name/body
                inner = child
                if child.type == "decorated_definition":
                    inner = child.child_by_field_name("definition") or child

                name = _extract_name(inner, source_bytes)
                symbol_path = ".".join(symbol_stack + [name])
                docstring = _extract_docstring(inner, source_bytes, config)

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                num_lines = end_line - start_line

                if num_lines > MAX_CHUNK_LINES:
                    for s, e in _split_oversized(inner, source_bytes):
                        code_text = source_code.splitlines()[s:e + 1]
                        chunks.append(CodeChunk(
                            chunk_id=_make_chunk_id(repo, file_path, s + 1, e + 1),
                            repo=repo,
                            file_path=file_path,
                            language=language,
                            node_type=child.type,
                            symbol_name=name,
                            symbol_path=symbol_path,
                            parent_class=parent_class,
                            start_line=s + 1,
                            end_line=e + 1,
                            code="\n".join(code_text),
                            docstring=docstring if s == inner.start_point[0] else None,
                        ))
                else:
                    code_text = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
                    chunks.append(CodeChunk(
                        chunk_id=_make_chunk_id(repo, file_path, start_line, end_line),
                        repo=repo,
                        file_path=file_path,
                        language=language,
                        node_type=child.type,
                        symbol_name=name,
                        symbol_path=symbol_path,
                        parent_class=parent_class,
                        start_line=start_line,
                        end_line=end_line,
                        code=code_text,
                        docstring=docstring,
                    ))

                # Recurse into classes to find methods as their own chunks too,
                # but do NOT recurse into plain functions (keeps nested helper
                # functions merged with their parent for context).
                if child.type in config.class_node_types or (
                    child.type == "decorated_definition" and inner.type in config.class_node_types
                ):
                    walk(inner, symbol_stack + [name], parent_class=name)
            else:
                walk(child, symbol_stack, parent_class)

    walk(tree.root_node, [], None)

    # Module-level preamble: imports and top-level statements not captured above.
    preamble_lines = []
    for child in tree.root_node.children:
        if child.type not in config.chunk_node_types and child.start_point[0] < 40:
            text = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
            if text.strip():
                preamble_lines.append(text)
    if preamble_lines:
        preamble_code = "\n".join(preamble_lines)
        chunks.insert(0, CodeChunk(
            chunk_id=_make_chunk_id(repo, file_path, 1, 0),
            repo=repo,
            file_path=file_path,
            language=language,
            node_type="module_preamble",
            symbol_name=file_path,
            symbol_path=file_path,
            parent_class=None,
            start_line=1,
            end_line=len(preamble_lines),
            code=preamble_code,
        ))

    return chunks
