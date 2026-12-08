"""
Executable unit and persistence tests for `build_index()` in `src/indexing/pipeline.py`.

Uses `pytest`'s `tmp_path` fixture with isolated ChromaDB persistence
directories and a deterministic offline `EmbeddingBackend`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.test_recommender import recommend_tests
from src.indexing.embeddings import EmbeddingBackend
from src.indexing.pipeline import build_index
from src.indexing.vector_store import VectorStore
from src.parsing.call_graph import build_dependency_graph
from src.parsing.chunker import CodeChunk, chunk_file


class DeterministicOfflineEmbedder(EmbeddingBackend):
    """Deterministic offline embedder producing normalized 16-dim vectors."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim
        self.embedded_texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for token in text.lower().split():
                digest = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
                vec[digest % self._dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @property
    def dimension(self) -> int:
        return self._dim


def test_build_index_success_and_persists_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "sample_repo"
    (repo_dir / "auth").mkdir(parents=True)
    (repo_dir / "api").mkdir(parents=True)

    (repo_dir / "auth" / "session.py").write_text(
        '''class SessionManager:
    """Manages session validation."""

    def validate_token(self, token: str) -> bool:
        """Return True if token is non-empty."""
        if not token:
            return False
        return len(token) >= 6
''',
        encoding="utf-8",
    )
    (repo_dir / "api" / "routes.py").write_text(
        '''from auth.session import SessionManager

manager = SessionManager()


def handle_request(token: str) -> bool:
    """Validate incoming request token."""
    return manager.validate_token(token)
''',
        encoding="utf-8",
    )

    persist_dir = tmp_path / "chroma_success"
    embedder = DeterministicOfflineEmbedder()
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda: embedder)

    store, chunks = build_index(
        repo_root=repo_dir,
        repo_name="sample_repo",
        persist_dir=str(persist_dir),
        clean_reset=True,
    )

    assert isinstance(store, VectorStore)
    assert len(chunks) > 0
    assert all(isinstance(c, CodeChunk) for c in chunks)

    # Verify ChromaDB document count and indexed file lookup
    assert store.count() == len(chunks)
    session_rows = store.get_by_file("auth/session.py")
    assert len(session_rows) >= 2

    # Verify CodeChunk fields and AST call-graph links
    validate_chunk = next(c for c in chunks if c.symbol_path == "SessionManager.validate_token")
    assert validate_chunk.chunk_id
    assert validate_chunk.repo == "sample_repo"
    assert validate_chunk.file_path == "auth/session.py"
    assert validate_chunk.language == "python"
    assert validate_chunk.node_type == "function_definition"
    assert validate_chunk.symbol_name == "validate_token"
    assert validate_chunk.parent_class == "SessionManager"
    assert validate_chunk.start_line < validate_chunk.end_line
    assert validate_chunk.docstring == "Return True if token is non-empty."
    assert validate_chunk.parameters == ["self", "token: str"]
    assert "def validate_token" in validate_chunk.signature
    assert validate_chunk.complexity >= 2
    assert "handle_request" in validate_chunk.called_by

    route_chunk = next(c for c in chunks if c.symbol_path == "handle_request")
    assert "SessionManager.validate_token" in route_chunk.calls
    assert "from auth.session import SessionManager" in route_chunk.imports_used

    # Verify persisted JSON artifacts
    chunks_path = persist_dir / "chunks.json"
    graph_path = persist_dir / "dependency_graph.json"
    manifest_path = persist_dir / "index_manifest.json"
    assert chunks_path.is_file()
    assert graph_path.is_file()
    assert manifest_path.is_file()

    persisted_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    assert len(persisted_chunks) == len(chunks)
    assert {item["symbol_path"] for item in persisted_chunks} >= {
        "SessionManager",
        "SessionManager.validate_token",
        "handle_request",
    }

    persisted_graph = json.loads(graph_path.read_text(encoding="utf-8"))
    assert persisted_graph["stats"]["file_count"] == 2
    assert persisted_graph["file_imports"]["api/routes.py"] == ["auth/session.py"]
    assert any(
        e["type"] == "calls"
        and e["source_symbol"] == "handle_request"
        and e["target_symbol"] == "SessionManager.validate_token"
        for e in persisted_graph["edges"]
    )

    persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert persisted_manifest["repo_name"] == "sample_repo"
    assert persisted_manifest["repo_root"] == str(repo_dir.resolve())
    assert persisted_manifest["file_count"] == 2
    assert persisted_manifest["chunk_count"] == len(chunks)
    assert set(persisted_manifest["file_hashes"].keys()) == {"auth/session.py", "api/routes.py"}


def test_build_index_accepts_string_repo_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "str_repo"
    repo_dir.mkdir()
    (repo_dir / "mod.py").write_text("def ping():\n    return 'pong'\n", encoding="utf-8")
    persist_dir = tmp_path / "chroma_str_repo"

    embedder = DeterministicOfflineEmbedder()
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda: embedder)

    store, chunks = build_index(
        repo_root=str(repo_dir),
        repo_name="str_repo",
        persist_dir=str(persist_dir),
        clean_reset=True,
    )

    assert store.count() == len(chunks)
    assert any(c.symbol_path == "ping" for c in chunks)


def test_build_index_empty_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    persist_dir = tmp_path / "chroma_empty"

    embedder = DeterministicOfflineEmbedder()
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda: embedder)

    store, chunks = build_index(
        repo_root=empty_repo,
        repo_name="empty_repo",
        persist_dir=str(persist_dir),
        clean_reset=True,
    )

    assert chunks == []
    assert store.count() == 0
    assert embedder.embedded_texts == []

    assert json.loads((persist_dir / "chunks.json").read_text(encoding="utf-8")) == []
    persisted_graph = json.loads((persist_dir / "dependency_graph.json").read_text(encoding="utf-8"))
    assert persisted_graph["nodes"] == []
    assert persisted_graph["edges"] == []

    persisted_manifest = json.loads((persist_dir / "index_manifest.json").read_text(encoding="utf-8"))
    assert persisted_manifest["repo_name"] == "empty_repo"
    assert persisted_manifest["file_count"] == 0
    assert persisted_manifest["chunk_count"] == 0
    assert persisted_manifest["file_hashes"] == {}


def test_build_index_invalid_repo_root_raises_expected_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = DeterministicOfflineEmbedder()
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda: embedder)

    with pytest.raises(TypeError):
        build_index(
            repo_root=None,  # type: ignore[arg-type]
            repo_name="invalid_none",
            persist_dir=str(tmp_path / "chroma_none"),
        )

    with pytest.raises(TypeError):
        build_index(
            repo_root=12345,  # type: ignore[arg-type]
            repo_name="invalid_int",
            persist_dir=str(tmp_path / "chroma_int"),
        )

    with pytest.raises(ValueError):
        build_index(
            repo_root="   ",
            repo_name="invalid_blank",
            persist_dir=str(tmp_path / "chroma_blank"),
        )

    missing_repo = tmp_path / "missing_repo"
    with pytest.raises(FileNotFoundError):
        build_index(
            repo_root=missing_repo,
            repo_name="missing_repo",
            persist_dir=str(tmp_path / "chroma_missing"),
        )

    file_as_repo = tmp_path / "not_a_directory.py"
    file_as_repo.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        build_index(
            repo_root=file_as_repo,
            repo_name="file_as_repo",
            persist_dir=str(tmp_path / "chroma_file"),
        )


def test_build_index_invalid_persist_dir_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "valid_repo"
    repo_dir.mkdir()
    embedder = DeterministicOfflineEmbedder()
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda: embedder)

    for bad_persist in (None, "", "   "):
        with pytest.raises(ValueError):
            build_index(
                repo_root=repo_dir,
                repo_name="valid_repo",
                persist_dir=bad_persist,  # type: ignore[arg-type]
            )


def test_generated_pytest_template_for_build_index_has_no_placeholders_or_generic_exceptions() -> None:
    pipeline_path = Path(__file__).resolve().parent.parent / "src" / "indexing" / "pipeline.py"
    source = pipeline_path.read_text(encoding="utf-8")
    chunks = chunk_file("repo", "src/indexing/pipeline.py", source)
    graph = build_dependency_graph(chunks)

    rec = recommend_tests(chunks, graph, target="build_index")
    assert len(rec["pytest_templates"]) == 1
    template_code = rec["pytest_templates"][0]["template_code"]

    assert "..." not in template_code
    assert "pytest.raises(Exception)" not in template_code
    assert "\n    pass\n" not in template_code
    assert "NOT executed" in template_code
    assert "test_build_index_happy_path(tmp_path)" in template_code
