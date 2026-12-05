"""
Unit tests for parsing, AST call-graph resolution, symbol index, and security helpers.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import safe_resolve_subpath, validate_git_url
from src.parsing.call_graph import build_call_graph, build_dependency_graph
from src.parsing.chunker import CodeChunk, chunk_file
from src.retrieval.symbol_index import SymbolIndex


def test_javascript_arrow_functions_and_classes():
    js_code = """
import { helper } from './utils';

const PORT = 8080;

const fetchUser = async (id) => {
    return helper(id);
};

class UserService {
    getUser(id) {
        return fetchUser(id);
    }
}
"""
    chunks = chunk_file("repo", "src/user.js", js_code)
    names = {c.symbol_path for c in chunks}
    assert "fetchUser" in names
    assert "UserService" in names
    assert "UserService.getUser" in names
    # Constant PORT = 8080 should NOT be chunked as a function
    assert "PORT" not in names


def test_go_struct_and_receiver_methods():
    go_code = """
package auth

import "fmt"

type SessionSvc struct {
    secret string
}

func (s *SessionSvc) Validate(token string) bool {
    fmt.Println(token)
    return len(token) > 0
}
"""
    chunks = chunk_file("repo", "auth/svc.go", go_code)
    names = {c.symbol_path for c in chunks}
    assert "SessionSvc" in names
    assert "SessionSvc.Validate" in names


def test_ast_call_graph_ignores_comments_and_strings_and_resolves_imports():
    auth_code = '''
class SessionManager:
    def validate_session_token(self, token: str) -> bool:
        return self._verify(token)

    def _verify(self, token: str) -> bool:
        return bool(token)
'''
    api_code = '''
from auth.session import SessionManager

mgr = SessionManager()

def auth_required(req):
    # validate_session_token(fake) in comment must be ignored
    msg = "calling _verify(x) in string literal"
    if not mgr.validate_session_token(req):
        return False
    return True
'''
    chunks = chunk_file("repo", "auth/session.py", auth_code) + chunk_file("repo", "api/middleware.py", api_code)
    graph = build_dependency_graph(chunks)

    auth_req = next(c for c in chunks if c.symbol_path == "auth_required")
    validate = next(c for c in chunks if c.symbol_path == "SessionManager.validate_session_token")
    verify = next(c for c in chunks if c.symbol_path == "SessionManager._verify")

    assert "SessionManager.validate_session_token" in auth_req.calls
    assert "SessionManager._verify" not in auth_req.calls  # was in a string literal
    assert "auth_required" in validate.called_by
    assert "SessionManager._verify" in validate.calls
    assert "SessionManager.validate_session_token" in verify.called_by
    assert graph["file_imports"]["api/middleware.py"] == ["auth/session.py"]


def test_codechunk_json_roundtrip():
    chunks = chunk_file("repo", "a.py", "def hello(x):\n    if x:\n        return 1\n    return 0\n")
    fn = next(c for c in chunks if c.symbol_name == "hello")
    assert fn.complexity >= 2
    assert fn.parameters == ["x"]
    restored = CodeChunk.from_dict(fn.to_dict())
    assert restored.chunk_id == fn.chunk_id
    assert restored.complexity == fn.complexity
    assert restored.parameters == fn.parameters


def test_symbol_index_matches_qualified_and_unqualified():
    chunks = chunk_file(
        "repo",
        "auth/session.py",
        "class SessionManager:\n    def validate(self):\n        return True\n",
    )
    idx = SymbolIndex(chunks)
    assert len(idx.exact_symbol_match("validate")) == 1
    assert len(idx.exact_symbol_match("SessionManager.validate")) == 1
    assert len(idx.find_by_file_suffix("session.py")) >= 1


def test_security_path_and_url_validation(tmp_path):
    with pytest.raises(ValueError):
        safe_resolve_subpath(tmp_path, "../../etc/passwd")
    with pytest.raises(ValueError):
        validate_git_url("--upload-pack=evil https://github.com/a/b")
    with pytest.raises(ValueError):
        validate_git_url("file:///etc/passwd")
    assert validate_git_url("https://github.com/psf/requests") == "https://github.com/psf/requests"
