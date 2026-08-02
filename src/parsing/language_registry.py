"""
Language registry: maps file extensions to Tree-sitter grammars and defines
which AST node types are considered "chunk-worthy" (i.e. represent a logical
code unit such as a function, method, or class) for each language.

Adding a new language only requires adding an entry here, as long as
tree-sitter-languages ships a grammar for it.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LanguageConfig:
    name: str                      # tree-sitter-languages grammar name
    extensions: tuple              # file extensions handled by this config
    chunk_node_types: tuple        # AST node types that become top-level chunks
    name_field_candidates: tuple = ("name", "identifier")  # fields likely holding the symbol name
    class_node_types: tuple = field(default_factory=tuple)  # subset that represent classes/containers
    docstring_node_types: tuple = field(default_factory=tuple)  # node types that hold docstrings/comments


LANGUAGE_CONFIGS = {
    "python": LanguageConfig(
        name="python",
        extensions=(".py", ".pyi"),
        chunk_node_types=("function_definition", "class_definition", "decorated_definition"),
        class_node_types=("class_definition",),
        docstring_node_types=("expression_statement",),
    ),
    "javascript": LanguageConfig(
        name="javascript",
        extensions=(".js", ".jsx", ".mjs", ".cjs"),
        chunk_node_types=(
            "function_declaration",
            "class_declaration",
            "method_definition",
            "lexical_declaration",  # covers `const foo = () => {}` at top level
        ),
        class_node_types=("class_declaration",),
        docstring_node_types=("comment",),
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
    ),
    "go": LanguageConfig(
        name="go",
        extensions=(".go",),
        chunk_node_types=("function_declaration", "method_declaration", "type_declaration"),
        class_node_types=("type_declaration",),
        docstring_node_types=("comment",),
    ),
    "java": LanguageConfig(
        name="java",
        extensions=(".java",),
        chunk_node_types=("method_declaration", "class_declaration", "interface_declaration", "constructor_declaration"),
        class_node_types=("class_declaration", "interface_declaration"),
        docstring_node_types=("block_comment", "line_comment"),
    ),
}

EXTENSION_TO_LANGUAGE = {
    ext: cfg.name
    for cfg in LANGUAGE_CONFIGS.values()
    for ext in cfg.extensions
}


def get_language_for_file(file_path: str) -> str | None:
    """Return the registered language name for a file path, or None if unsupported."""
    for ext, lang in EXTENSION_TO_LANGUAGE.items():
        if file_path.endswith(ext):
            return lang
    return None


def get_config(language: str) -> LanguageConfig:
    return LANGUAGE_CONFIGS[language]
