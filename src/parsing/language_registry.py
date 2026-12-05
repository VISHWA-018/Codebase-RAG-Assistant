"""
Language registry: maps file extensions to Tree-sitter grammars and defines
which AST node types represent logical code units, imports, calls, strings,
comments, and control-flow branches for each supported language.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LanguageConfig:
    name: str
    extensions: tuple[str, ...]
    chunk_node_types: tuple[str, ...]
    name_field_candidates: tuple[str, ...] = ("name", "identifier")
    class_node_types: tuple[str, ...] = field(default_factory=tuple)
    docstring_node_types: tuple[str, ...] = field(default_factory=tuple)
    import_node_types: tuple[str, ...] = field(default_factory=tuple)
    call_node_types: tuple[str, ...] = field(default_factory=tuple)
    string_node_types: tuple[str, ...] = field(default_factory=tuple)
    comment_node_types: tuple[str, ...] = field(default_factory=tuple)
    branch_node_types: tuple[str, ...] = field(default_factory=tuple)


LANGUAGE_CONFIGS: dict[str, LanguageConfig] = {
    "python": LanguageConfig(
        name="python",
        extensions=(".py", ".pyi"),
        chunk_node_types=("function_definition", "class_definition", "decorated_definition"),
        class_node_types=("class_definition",),
        docstring_node_types=("expression_statement",),
        import_node_types=("import_statement", "import_from_statement"),
        call_node_types=("call",),
        string_node_types=("string", "concatenated_string"),
        comment_node_types=("comment",),
        branch_node_types=(
            "if_statement",
            "elif_clause",
            "for_statement",
            "while_statement",
            "try_statement",
            "except_clause",
            "conditional_expression",
            "match_statement",
            "case_clause",
        ),
    ),
    "javascript": LanguageConfig(
        name="javascript",
        extensions=(".js", ".jsx", ".mjs", ".cjs"),
        chunk_node_types=(
            "function_declaration",
            "class_declaration",
            "method_definition",
            "lexical_declaration",
        ),
        class_node_types=("class_declaration",),
        docstring_node_types=("comment",),
        import_node_types=("import_statement",),
        call_node_types=("call_expression", "new_expression"),
        string_node_types=("string", "template_string"),
        comment_node_types=("comment",),
        branch_node_types=(
            "if_statement",
            "for_statement",
            "for_in_statement",
            "while_statement",
            "switch_statement",
            "case_clause",
            "try_statement",
            "catch_clause",
            "ternary_expression",
        ),
    ),
    "typescript": LanguageConfig(
        name="typescript",
        extensions=(".ts", ".tsx"),
        chunk_node_types=(
            "function_declaration",
            "class_declaration",
            "method_definition",
            "interface_declaration",
            "lexical_declaration",
        ),
        class_node_types=("class_declaration", "interface_declaration"),
        docstring_node_types=("comment",),
        import_node_types=("import_statement",),
        call_node_types=("call_expression", "new_expression"),
        string_node_types=("string", "template_string"),
        comment_node_types=("comment",),
        branch_node_types=(
            "if_statement",
            "for_statement",
            "for_in_statement",
            "while_statement",
            "switch_statement",
            "case_clause",
            "try_statement",
            "catch_clause",
            "ternary_expression",
        ),
    ),
    "go": LanguageConfig(
        name="go",
        extensions=(".go",),
        chunk_node_types=("function_declaration", "method_declaration", "type_declaration"),
        class_node_types=("type_declaration",),
        docstring_node_types=("comment",),
        import_node_types=("import_declaration",),
        call_node_types=("call_expression",),
        string_node_types=("interpreted_string_literal", "raw_string_literal"),
        comment_node_types=("comment",),
        branch_node_types=(
            "if_statement",
            "for_statement",
            "expression_switch_statement",
            "type_switch_statement",
            "select_statement",
        ),
    ),
    "java": LanguageConfig(
        name="java",
        extensions=(".java",),
        chunk_node_types=("method_declaration", "class_declaration", "interface_declaration", "constructor_declaration"),
        class_node_types=("class_declaration", "interface_declaration"),
        docstring_node_types=("block_comment", "line_comment"),
        import_node_types=("import_declaration",),
        call_node_types=("method_invocation", "object_creation_expression"),
        string_node_types=("string_literal",),
        comment_node_types=("block_comment", "line_comment"),
        branch_node_types=(
            "if_statement",
            "for_statement",
            "enhanced_for_statement",
            "while_statement",
            "switch_expression",
            "try_statement",
            "catch_clause",
            "ternary_expression",
        ),
    ),
}

EXTENSION_TO_LANGUAGE = {
    ext: cfg.name
    for cfg in LANGUAGE_CONFIGS.values()
    for ext in cfg.extensions
}


def get_language_for_file(file_path: str) -> str | None:
    """Return the registered language name for a file path, or None if unsupported."""
    lower = file_path.lower()
    for ext, lang in sorted(EXTENSION_TO_LANGUAGE.items(), key=lambda kv: len(kv[0]), reverse=True):
        if lower.endswith(ext):
            return lang
    return None


def get_config(language: str) -> LanguageConfig:
    return LANGUAGE_CONFIGS[language]
