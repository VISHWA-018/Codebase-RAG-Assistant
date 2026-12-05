"""
Unit tests for AI Test Case Recommendation and Automatic Architecture Generator.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.architecture_generator import generate_architecture
from src.analysis.test_recommender import recommend_tests
from src.parsing.call_graph import build_dependency_graph
from src.parsing.chunker import chunk_file


def _sample_chunks_and_graph():
    auth_py = '''
class SessionManager:
    def validate_session_token(self, token: str) -> bool:
        if not token:
            raise ValueError("Empty token")
        return len(token) > 5
'''
    api_py = '''
from auth.session import SessionManager

mgr = SessionManager()

def auth_required(req):
    if not mgr.validate_session_token(req):
        raise PermissionError("Unauthorized")
    return True
'''
    test_py = '''
from auth.session import SessionManager

def test_valid_session():
    mgr = SessionManager()
    assert mgr.validate_session_token("abcdefg") is True
'''
    chunks = (
        chunk_file("sample", "auth/session.py", auth_py)
        + chunk_file("sample", "api/middleware.py", api_py)
        + chunk_file("sample", "tests/test_session.py", test_py)
    )
    graph = build_dependency_graph(chunks)
    return chunks, graph


def test_test_recommender_maps_tests_and_generates_templates():
    chunks, graph = _sample_chunks_and_graph()
    rec = recommend_tests(chunks, graph, target="SessionManager.validate_session_token")

    assert "tests/test_session.py" in rec["existing_test_files"]
    assert any(t["test_name"] == "test_valid_session" for t in rec["recommended_existing_tests"])
    assert len(rec["uncovered_paths"]) >= 1
    assert any(s["category"] == "error_handling" for s in rec["missing_scenarios"])
    assert len(rec["pytest_templates"]) == 1
    tmpl = rec["pytest_templates"][0]
    assert tmpl["execution_status"] == "not_executed"
    assert "pytest.raises(ValueError)" in tmpl["template_code"]
    assert "not been executed" in rec["disclaimer"].lower()


def test_architecture_generator_produces_mermaid_and_markdown():
    chunks, graph = _sample_chunks_and_graph()
    arch = generate_architecture(chunks, graph, repo_name="sample_repo")

    mod_names = {m["module"] for m in arch["modules"]}
    assert "auth" in mod_names
    assert "api" in mod_names
    assert "flowchart TD" in arch["diagrams"]["system_flowchart"]
    assert "classDiagram" in arch["diagrams"]["class_diagram"]
    assert "sequenceDiagram" in arch["diagrams"]["execution_sequence"]
    assert "```mermaid" in arch["architecture_markdown"]
    assert len(arch["entry_points"]) >= 1
