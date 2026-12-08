"""
Offline mocked integration tests for Step 2:
  - FastAPI /api/ask, /api/explain, /api/settings across Gemini, Anthropic, Retrieval Only
  - Error handling (missing keys, 429 rate limit, 401 invalid key, empty response)
  - CLI --provider selection and model defaults
  - Secondary LLM callers (recommend_tests, generate_architecture, run_evaluation_experiment)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.architecture_generator import generate_architecture
from src.analysis.test_recommender import recommend_tests
from src.api import app
from src.cli import main as cli_main
from src.evaluation.evaluator import run_evaluation_experiment
from src.indexing.embeddings import EmbeddingBackend
from src.indexing.pipeline import build_index
from src.storage.index_store import load_dependency_graph


class OfflineTestEmbedder(EmbeddingBackend):
    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for tok in text.lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % self._dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @property
    def dimension(self) -> int:
        return self._dim


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "ANTHROPIC_API_KEY",
        "DEFAULT_LLM_MODEL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


def _setup_sample_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    embedder = OfflineTestEmbedder()
    monkeypatch.setattr("src.api.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.cli.get_embedding_backend", lambda *a, **kw: embedder)

    sample_repo = Path(__file__).resolve().parent.parent / "examples" / "sample_repo"
    persist_dir = tmp_path / "step2_db"
    store, chunks = build_index(sample_repo, "sample_repo", str(persist_dir), clean_reset=True)
    graph = load_dependency_graph(persist_dir)
    return persist_dir, store, chunks, graph


def test_api_ask_and_explain_with_mocked_gemini(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, _store, _chunks, _graph = _setup_sample_index(tmp_path, monkeypatch)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key-abc123")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    captured_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(
                text="Session tokens are validated in (auth/session.py:22-28)."
            )

    class FakeClient:
        def __init__(self, *, api_key=None, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("google.genai.Client", FakeClient)

    client = TestClient(app)

    ask_res = client.post(
        "/api/ask",
        json={"question": "explain validate_session_token", "persist_dir": str(persist_dir)},
    )
    assert ask_res.status_code == 200
    body = ask_res.json()
    assert body["provider"] == "gemini"
    assert body["model"] == "gemini-2.5-flash"
    assert "(auth/session.py:22-28)" in body["answer"]
    assert captured_calls[0]["model"] == "gemini-2.5-flash"

    explain_res = client.post(
        "/api/explain",
        json={"target": "SessionManager.validate_session_token", "persist_dir": str(persist_dir), "provider": "gemini"},
    )
    assert explain_res.status_code == 200
    ebody = explain_res.json()
    assert ebody["source"] == "gemini"
    assert ebody["provider"] == "gemini"
    assert ebody["model"] == "gemini-2.5-flash"
    assert "auth/session.py" in ebody["explanation"]


def test_api_anthropic_compatibility_and_retrieval_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, _store, _chunks, _graph = _setup_sample_index(tmp_path, monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-ant-key-xyz789")

    captured: dict = {}

    class FakeMessages:
        def create(self, *, model, max_tokens, system, messages):
            captured["model"] = model
            return SimpleNamespace(content=[SimpleNamespace(text="Anthropic answer (auth/session.py:22-28).")])

    class FakeAnthropic:
        def __init__(self, *, api_key=None):
            self.messages = FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeAnthropic))

    client = TestClient(app)

    ant_res = client.post(
        "/api/ask",
        json={"question": "explain validate_session_token", "persist_dir": str(persist_dir), "provider": "anthropic"},
    )
    assert ant_res.status_code == 200
    assert ant_res.json()["provider"] == "anthropic"
    assert ant_res.json()["model"] == "claude-sonnet-4-6"
    assert captured["model"] == "claude-sonnet-4-6"

    # Retrieval-only mode never invokes Anthropic or Gemini
    def fail_if_called(*_a, **_kw):
        raise AssertionError("LLM should not be called in retrieval_only mode")

    monkeypatch.setattr("google.genai.Client", fail_if_called)
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=fail_if_called))

    ro_res = client.post(
        "/api/ask",
        json={"question": "explain validate_session_token", "persist_dir": str(persist_dir), "provider": "retrieval_only"},
    )
    assert ro_res.status_code == 200
    assert ro_res.json()["provider"] == "retrieval_only"
    assert len(ro_res.json()["chunks"]) >= 1

    # No-keys auto fallback -> retrieval_only (200 OK)
    _clear_provider_env(monkeypatch)
    auto_ro_res = client.post(
        "/api/ask",
        json={"question": "explain validate_session_token", "persist_dir": str(persist_dir)},
    )
    assert auto_ro_res.status_code == 200
    assert auto_ro_res.json()["provider"] == "retrieval_only"


def test_api_error_handling_and_missing_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, _store, _chunks, _graph = _setup_sample_index(tmp_path, monkeypatch)
    client = TestClient(app)

    # 1. Explicit provider="gemini" without GEMINI_API_KEY -> 400
    missing_res = client.post(
        "/api/ask",
        json={"question": "explain auth", "persist_dir": str(persist_dir), "provider": "gemini"},
    )
    assert missing_res.status_code == 400
    assert "GEMINI_API_KEY" in missing_res.json()["detail"]

    # 2. Invalid provider -> 400
    bad_prov_res = client.post(
        "/api/ask",
        json={"question": "explain auth", "persist_dir": str(persist_dir), "provider": "unknown_provider"},
    )
    assert bad_prov_res.status_code == 400

    # 3. Rate limit (429) & invalid key (401) without leaking raw secret
    secret = "gemini-super-secret-value-0001"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    class RateLimitModels:
        def generate_content(self, **_kwargs):
            raise genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED", "status": "RESOURCE_EXHAUSTED"}})

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=RateLimitModels()))
    rl_res = client.post(
        "/api/ask",
        json={"question": "explain auth", "persist_dir": str(persist_dir), "provider": "gemini"},
    )
    assert rl_res.status_code == 429
    assert secret not in rl_res.text

    class BadKeyModels:
        def generate_content(self, **_kwargs):
            raise genai_errors.APIError(401, {"error": {"message": f"API_KEY_INVALID {secret}"}})

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=BadKeyModels()))
    ak_res = client.post(
        "/api/ask",
        json={"question": "explain auth", "persist_dir": str(persist_dir), "provider": "gemini"},
    )
    assert ak_res.status_code == 401
    assert secret not in ak_res.text


def test_api_settings_masks_all_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    client = TestClient(app)

    gem_secret = "AIzaSySecretGeminiValue9876"
    ant_secret = "sk-ant-SecretAnthropicValue4321"

    post_res = client.post(
        "/api/settings",
        json={
            "llm_provider": "gemini",
            "gemini_model": "gemini-2.5-flash",
            "gemini_api_key": gem_secret,
            "anthropic_api_key": ant_secret,
        },
    )
    assert post_res.status_code == 200
    data = post_res.json()
    assert data["llm_provider"] == "gemini"
    assert data["gemini_model"] == "gemini-2.5-flash"
    assert data["gemini_configured"] is True
    assert data["anthropic_configured"] is True
    assert gem_secret not in str(data)
    assert ant_secret not in str(data)
    assert "..." in data["gemini_key_masked"]

    get_res = client.get("/api/settings")
    assert get_res.status_code == 200
    assert gem_secret not in get_res.text
    assert ant_secret not in get_res.text


def test_cli_provider_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, _store, _chunks, _graph = _setup_sample_index(tmp_path, monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-cli-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    seen: dict = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            seen["model"] = model
            return SimpleNamespace(text="CLI Gemini synthesis (auth/session.py:22-28).")

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=FakeModels()))

    monkeypatch.setattr(
        sys,
        "argv",
        ["src.cli", "ask", "explain validate_session_token", "--provider", "gemini", "--persist-dir", str(persist_dir)],
    )
    cli_main()
    out = capsys.readouterr().out
    assert seen["model"] == "gemini-2.5-flash"
    assert "CLI Gemini synthesis" in out

    # Retrieval-only via CLI --provider retrieval_only
    monkeypatch.setattr(
        sys,
        "argv",
        ["src.cli", "ask", "explain validate_session_token", "--provider", "retrieval_only", "--persist-dir", str(persist_dir)],
    )
    cli_main()
    ro_out = capsys.readouterr().out
    assert "Retrieval-only mode" in ro_out


def test_secondary_llm_callers_use_shared_gemini_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, store, chunks, graph = _setup_sample_index(tmp_path, monkeypatch)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-secondary-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    models_called: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            models_called.append(model)
            return SimpleNamespace(text="Grounded Gemini analysis citing (auth/session.py:22-28).")

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=FakeModels()))

    rec = recommend_tests(chunks, graph, target="SessionManager.validate_session_token", use_llm=True)
    assert "Grounded Gemini analysis" in (rec["llm_suggestions"] or "")

    arch = generate_architecture(chunks, graph, repo_name="sample_repo", use_llm=True)
    assert "Grounded Gemini analysis" in arch["execution_flow_explanation"]

    eval_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        strategies=["auto"],
        top_k=4,
        evaluate_answers=True,
    )
    assert eval_run["llm_evaluated"] is True
    assert "gemini" in eval_run["llm_note"].lower()
    assert eval_run["strategies"][0]["answer_faithfulness"] is not None
    assert all(m == "gemini-2.5-flash" for m in models_called)
