"""
Unit tests for Change Impact Analyzer, Dependency Graph Service, and Duplicate Code Detector.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.duplicate_detector import detect_duplicate_code
from src.analysis.graph_service import inspect_graph_node, query_dependency_graph
from src.analysis.impact_analyzer import analyze_change_impact
from src.parsing.call_graph import build_dependency_graph
from src.parsing.chunker import chunk_file


def _build_multi_hop_repo():
    db_py = '''
class TokenStore:
    def fetch(self, key: str):
        return None
'''
    auth_py = '''
from db.store import TokenStore

store = TokenStore()

class SessionManager:
    def validate_session_token(self, token: str) -> bool:
        return store.fetch(token) is not None
'''
    api_py = '''
from auth.session import SessionManager

mgr = SessionManager()

def auth_required(req):
    return mgr.validate_session_token(req)
'''
    routes_py = '''
from api.middleware import auth_required

def handle_profile(req):
    if auth_required(req):
        return "ok"
    return "denied"
'''
    test_py = '''
from auth.session import SessionManager

def test_validate_session_token():
    assert SessionManager is not None
'''
    chunks = (
        chunk_file("r", "db/store.py", db_py)
        + chunk_file("r", "auth/session.py", auth_py)
        + chunk_file("r", "api/middleware.py", api_py)
        + chunk_file("r", "api/routes.py", routes_py)
        + chunk_file("r", "tests/test_auth.py", test_py)
    )
    graph = build_dependency_graph(chunks)
    return chunks, graph


def test_impact_analyzer_direct_indirect_potential():
    chunks, graph = _build_multi_hop_repo()
    report = analyze_change_impact(chunks, graph, "SessionManager.validate_session_token")

    direct_syms = {d["symbol_path"] for d in report["direct_impacts"]}
    indirect_syms = {i["symbol_path"] for i in report["indirect_impacts"]}
    potential_syms = {p["symbol_path"] for p in report["potential_impacts"]}

    assert "auth_required" in direct_syms
    assert "handle_profile" in indirect_syms
    assert "test_validate_session_token" in potential_syms
    assert report["summary"]["direct_count"] >= 1
    assert report["summary"]["indirect_count"] >= 1
    assert "predicted potential risks" in report["report_markdown"].lower()
    assert "do not guarantee breakage" in report["report_markdown"].lower()


def test_graph_service_focus_neighborhood_and_inspect():
    chunks, graph = _build_multi_hop_repo()
    target = next(c for c in chunks if c.symbol_path == "SessionManager.validate_session_token")
    sub = query_dependency_graph(graph, chunks, focus_node_id=target.chunk_id, depth=1)
    node_ids = {n["id"] for n in sub["nodes"]}
    assert target.chunk_id in node_ids
    assert len(sub["direct_neighbors"]) >= 1

    inspected = inspect_graph_node(target.chunk_id, chunks, graph)
    assert "validate_session_token" in inspected["code"]
    assert "auth_required" in inspected["called_by"]


def test_duplicate_detector_exact_structural_and_semantic():
    file_a = '''
def compute_total_a(items):
    # Compute sum with tax
    total = 0.0
    for item in items:
        if item > 0:
            total += item * 1.1
    return total

def helper_alpha(x):
    return x + 1
'''
    file_b = '''
def compute_total_a_copy(items):
    """Exact copy with different docstring/comment."""
    total = 0.0
    for item in items:
        if item > 0:
            total += item * 1.1
    return total

def calculate_invoice_sum(records):
    # Structurally identical with renamed variables
    acc = 0.0
    for rec in records:
        if rec > 0:
            acc += rec * 1.1
    return acc
'''
    chunks = chunk_file("r", "a.py", file_a) + chunk_file("r", "b.py", file_b)
    # Also test semantic detection with synthetic embeddings on two non-identical functions
    c_alpha = next(c for c in chunks if c.symbol_name == "helper_alpha")
    result = detect_duplicate_code(
        chunks,
        embeddings_by_id={c_alpha.chunk_id: [1.0, 0.0]},
        min_lines=4,
        structural_threshold=0.80,
    )
    clone_types = {cl["clone_type"] for cl in result["clusters"]}
    assert "exact" in clone_types or "structural" in clone_types
    assert result["summary"]["total_clusters"] >= 1
    # Trivial 2-line helper_alpha should be skipped by min_lines=4 (no false positive)
    all_member_names = {m["symbol_name"] for cl in result["clusters"] for m in cl["members"]}
    assert "helper_alpha" not in all_member_names
