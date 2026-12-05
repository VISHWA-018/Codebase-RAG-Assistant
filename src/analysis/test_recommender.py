"""
AI Test Case Recommendation Engine (Phase 5).

Identifies existing test files, maps tests to functions and modules,
analyses AST branches/exceptions/parameters on target functions, recommends
relevant existing tests, surfaces potentially uncovered execution paths,
and generates runnable pytest templates (explicitly marked as not executed).
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any

from tree_sitter_languages import get_parser

from src.parsing.chunker import CodeChunk
from src.parsing.language_registry import get_config


def is_test_file(file_path: str) -> bool:
    norm = file_path.replace("\\", "/").lower()
    name = norm.split("/")[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name.endswith("_test.go")
        or ".test." in name
        or ".spec." in name
        or name.endswith("test.java")
        or "/tests/" in f"/{norm}"
        or norm.startswith("tests/")
    )


def _analyze_function_paths(chunk: CodeChunk) -> dict[str, Any]:
    """Inspect a function's AST to identify branches, raised exceptions, and edge conditions."""
    raised_exceptions: list[str] = []
    has_conditionals = False
    has_loops = False
    has_try_except = False
    checks_none = bool(re.search(r"\b(is None|is not None|== null|!= null|=== undefined|== nil)\b", chunk.code))
    checks_empty = bool(re.search(r"\b(not \w+|len\(|== 0|<= 0|< 0|\.length)\b", chunk.code))

    try:
        cfg = get_config(chunk.language)
        tree = get_parser(chunk.language).parse(chunk.code.encode("utf-8"))
        src = chunk.code.encode("utf-8")
        branch_types = set(cfg.branch_node_types)
        stack = [tree.root_node]
        while stack:
            node = stack.pop()
            if node.type in branch_types:
                if "if" in node.type or "switch" in node.type or "conditional" in node.type or "ternary" in node.type:
                    has_conditionals = True
                if "for" in node.type or "while" in node.type:
                    has_loops = True
                if "try" in node.type or "except" in node.type or "catch" in node.type:
                    has_try_except = True
            if node.type in ("raise_statement", "throw_statement"):
                text = src[node.start_byte:node.end_byte].decode("utf-8", errors="replace").strip()
                raised_exceptions.append(text)
            stack.extend(node.children)
    except Exception:
        pass

    # Also detect explicit `raise X(...)` or `throw new X(...)`
    for m in re.findall(r"\braise\s+([A-Za-z_][A-Za-z0-9_]*)", chunk.code):
        if m not in raised_exceptions:
            raised_exceptions.append(m)

    return {
        "has_conditionals": has_conditionals,
        "has_loops": has_loops,
        "has_try_except": has_try_except,
        "checks_none": checks_none,
        "checks_empty": checks_empty,
        "raised_exceptions": raised_exceptions[:8],
    }


def _build_pytest_template(chunk: CodeChunk, paths: dict[str, Any]) -> str:
    """Generate a deterministic, unexecuted pytest test template for a function/method."""
    mod_import = chunk.file_path.replace("\\", "/").rsplit(".", 1)[0].replace("/", ".")
    fn_clean = re.sub(r"[^a-zA-Z0-9_]", "_", chunk.symbol_name).lower()
    params = [p.split(":")[0].split("=")[0].strip() for p in chunk.parameters if p.split(":")[0].strip() not in ("self", "cls")]
    call_args = ", ".join(f"{p}=..." for p in params)

    if chunk.parent_class:
        target_call = f"instance.{chunk.symbol_name}({call_args})"
        import_sym = chunk.parent_class
        setup_line = f"    instance = {chunk.parent_class}()  # TODO: provide constructor dependencies\n"
    else:
        target_call = f"{chunk.symbol_name}({call_args})"
        import_sym = chunk.symbol_name
        setup_line = ""

    lines = [
        f'"""Generated pytest template for {chunk.symbol_path} ({chunk.file_path}:{chunk.start_line}-{chunk.end_line}).',
        "NOTE: Template only — NOT executed. Review fixtures, inputs, and assertions before running pytest.",
        '"""',
        "import pytest",
        f"from {mod_import} import {import_sym}",
        "",
        "",
        f"def test_{fn_clean}_happy_path():",
    ]
    if setup_line:
        lines.append(setup_line.rstrip())
    lines.extend([
        f"    # Arrange valid inputs for parameters: {params or ['(none)']}",
        f"    result = {target_call}",
        "    assert result is not None  # Replace with expected value assertion",
        "",
    ])

    if paths["checks_none"] or paths["checks_empty"] or params:
        lines.extend([
            "",
            f"def test_{fn_clean}_edge_cases():",
        ])
        if setup_line:
            lines.append(setup_line.rstrip())
        lines.extend([
            "    # Test boundary / empty / None inputs",
            f"    # result = {target_call}",
            "    pass",
            "",
        ])

    if paths["raised_exceptions"] or paths["has_try_except"]:
        exc_name = "Exception"
        if paths["raised_exceptions"]:
            m = re.search(r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))", paths["raised_exceptions"][0])
            if m:
                exc_name = m.group(1)
        lines.extend([
            "",
            f"def test_{fn_clean}_error_handling():",
        ])
        if setup_line:
            lines.append(setup_line.rstrip())
        lines.extend([
            f"    with pytest.raises({exc_name}):",
            f"        {target_call}",
            "",
        ])

    return "\n".join(lines)


def recommend_tests(
    chunks: list[CodeChunk],
    graph: dict[str, Any],
    target: str | None = None,
    use_llm: bool = False,
    model: str = "claude-sonnet-4-6",
) -> dict[str, Any]:
    """
    Recommend existing tests, uncover missing test scenarios, and generate pytest templates
    for `target` (file_path or symbol_path) or the highest-risk symbols if target is omitted.
    """
    test_chunks = [c for c in chunks if is_test_file(c.file_path) and c.node_type != "module_preamble"]
    test_files = sorted({c.file_path for c in chunks if is_test_file(c.file_path)})
    prod_chunks = [
        c for c in chunks
        if not is_test_file(c.file_path)
        and c.node_type != "module_preamble"
        and "class" not in c.node_type
        and "interface" not in c.node_type
    ]

    # Select target functions
    if target and target.strip():
        t_norm = target.strip().replace("\\", "/")
        selected = [
            c for c in prod_chunks
            if c.symbol_path == t_norm
            or c.symbol_name == t_norm
            or c.file_path == t_norm
            or c.file_path.endswith(f"/{t_norm}")
            or c.chunk_id == t_norm
        ]
        if not selected:
            # Also allow class target -> pick its methods
            selected = [c for c in prod_chunks if c.parent_class == t_norm]
        if not selected:
            raise ValueError(f"No testable function or module found matching '{target}'.")
    else:
        # Rank top 5 non-test functions by complexity + caller count
        selected = sorted(
            prod_chunks,
            key=lambda c: (c.complexity + len(c.called_by) * 2),
            reverse=True,
        )[:5]

    file_imports = graph.get("file_imports", {})

    # Map existing tests -> production modules/functions
    recommended_existing: list[dict[str, Any]] = []
    seen_test_ids: set[str] = set()
    missing_scenarios: list[dict[str, Any]] = []
    uncovered_paths: list[dict[str, Any]] = []
    pytest_templates: list[dict[str, Any]] = []

    for fn in selected:
        fn_short = fn.symbol_name
        fn_mod_stem = fn.file_path.rsplit(".", 1)[0].split("/")[-1]
        matched_tests_for_fn: list[CodeChunk] = []

        for tc in test_chunks:
            reasons: list[str] = []
            if fn.symbol_path in tc.calls:
                reasons.append(f"Directly calls `{fn.symbol_path}`")
            if fn.file_path in file_imports.get(tc.file_path, []):
                reasons.append(f"Imports module `{fn.file_path}`")
            if fn_short in tc.code or fn_short.lower() in tc.symbol_name.lower():
                reasons.append(f"References `{fn_short}`")
            elif fn_mod_stem in tc.file_path.lower():
                reasons.append(f"Test file matches module `{fn_mod_stem}`")

            if reasons:
                matched_tests_for_fn.append(tc)
                if tc.chunk_id not in seen_test_ids:
                    seen_test_ids.add(tc.chunk_id)
                    recommended_existing.append({
                        "chunk_id": tc.chunk_id,
                        "test_name": tc.symbol_path,
                        "file_path": tc.file_path,
                        "start_line": tc.start_line,
                        "end_line": tc.end_line,
                        "target_symbol": fn.symbol_path,
                        "reasons": reasons,
                        "execution_status": "existing_test_not_executed",
                    })

        paths = _analyze_function_paths(fn)
        combined_test_code = "\n".join(tc.code.lower() for tc in matched_tests_for_fn)

        # Detect uncovered execution paths
        if not matched_tests_for_fn:
            uncovered_paths.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "severity": "high" if fn.complexity >= 3 or fn.called_by else "medium",
                "reason": "No existing test functions were mapped to this symbol.",
            })
            missing_scenarios.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "category": "happy_path",
                "scenario": f"Verify standard execution and return value of `{fn.symbol_path}`.",
            })

        if paths["has_conditionals"] and ("false" not in combined_test_code and "invalid" not in combined_test_code and "none" not in combined_test_code):
            uncovered_paths.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "severity": "medium",
                "reason": f"Contains {fn.complexity - 1} conditional/loop branch(es); false/negative branch not clearly exercised in mapped tests.",
            })
            missing_scenarios.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "category": "branch_coverage",
                "scenario": f"Test both true and false conditional branches in `{fn.symbol_path}` (complexity={fn.complexity}).",
            })

        if (paths["raised_exceptions"] or paths["has_try_except"]) and ("raises" not in combined_test_code and "error" not in combined_test_code and "fail" not in combined_test_code):
            uncovered_paths.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "severity": "high",
                "reason": f"Raises/catches exceptions ({', '.join(paths['raised_exceptions']) or 'try/except'}), but no error-path assertion detected in mapped tests.",
            })
            missing_scenarios.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "category": "error_handling",
                "scenario": f"Verify exception/failure behavior ({', '.join(paths['raised_exceptions']) or 'try/except'}) in `{fn.symbol_path}`.",
            })

        if (paths["checks_none"] or paths["checks_empty"]) and ("none" not in combined_test_code and "empty" not in combined_test_code):
            missing_scenarios.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "category": "boundary_case",
                "scenario": f"Test None/null/empty boundary inputs handled by `{fn.symbol_path}`.",
            })

        if fn.calls:
            missing_scenarios.append({
                "symbol_path": fn.symbol_path,
                "file_path": fn.file_path,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "category": "dependency_isolation",
                "scenario": f"Test `{fn.symbol_path}` with mocked/stubbed dependencies: {', '.join(fn.calls[:4])}.",
            })

        pytest_templates.append({
            "symbol_path": fn.symbol_path,
            "file_path": fn.file_path,
            "start_line": fn.start_line,
            "end_line": fn.end_line,
            "template_code": _build_pytest_template(fn, paths),
            "execution_status": "not_executed",
        })

    llm_suggestions = None
    if use_llm and os.getenv("ANTHROPIC_API_KEY") and selected:
        try:
            import anthropic

            client = anthropic.Anthropic()
            snippets = "\n\n".join(
                f"[{c.file_path}:{c.start_line}-{c.end_line}] {c.symbol_path}\n{c.code[:1200]}"
                for c in selected[:3]
            )
            resp = client.messages.create(
                model=model,
                max_tokens=900,
                system=(
                    "You are a senior QA/Python engineer. Suggest concise, high-value pytest scenarios "
                    "for the provided code. Cite file:line. Never claim any test has been executed or passed."
                ),
                messages=[{"role": "user", "content": f"Suggest test scenarios & edge cases for:\n\n{snippets}"}],
            )
            llm_suggestions = "".join(b.text for b in resp.content if hasattr(b, "text"))
        except Exception as exc:
            llm_suggestions = f"LLM enhancement unavailable: {exc}"

    return {
        "target": target or "(top high-risk symbols)",
        "existing_test_files": test_files,
        "existing_test_function_count": len(test_chunks),
        "analyzed_targets": [
            {
                "symbol_path": c.symbol_path,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "complexity": c.complexity,
                "calls": c.calls,
                "called_by": c.called_by,
            }
            for c in selected
        ],
        "recommended_existing_tests": recommended_existing,
        "uncovered_paths": uncovered_paths,
        "missing_scenarios": missing_scenarios,
        "pytest_templates": pytest_templates,
        "llm_suggestions": llm_suggestions,
        "disclaimer": "Recommended and generated pytest templates have NOT been executed. Run pytest locally to verify.",
    }
