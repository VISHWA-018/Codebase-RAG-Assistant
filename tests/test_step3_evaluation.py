"""
Offline mocked unit and API tests for Step 3: RAG Evaluation Reliability & Transparency.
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

from src.api import app
from src.evaluation.evaluator import run_evaluation_experiment
from src.indexing.embeddings import EmbeddingBackend
from src.indexing.pipeline import build_index
from src.storage.index_store import load_eval_runs


class OfflineEvalEmbedder(EmbeddingBackend):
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
    for var in ("LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL", "ANTHROPIC_API_KEY", "DEFAULT_LLM_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def _prepare_eval_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    embedder = OfflineEvalEmbedder()
    monkeypatch.setattr("src.api.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda *a, **kw: embedder)

    sample_repo = Path(__file__).resolve().parent.parent / "examples" / "sample_repo"
    persist_dir = tmp_path / "eval_step3_db"
    store, chunks = build_index(sample_repo, "sample_repo", str(persist_dir), clean_reset=True)
    dataset = [
        {
            "id": "case-1",
            "category": "symbol",
            "question": "Explain `validate_session_token`",
            "expected_symbols": ["SessionManager.validate_session_token"],
            "expected_files": ["auth/session.py"],
        },
        {
            "id": "case-2",
            "category": "dependency",
            "question": "What calls `validate_session_token`?",
            "expected_symbols": ["SessionManager.validate_session_token", "auth_required"],
            "expected_files": ["auth/session.py"],
        },
    ]
    return persist_dir, store, chunks, dataset


def test_eval_gemini_and_anthropic_faithfulness_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, store, chunks, dataset = _prepare_eval_index(tmp_path, monkeypatch)

    # 1. Gemini faithfulness evaluation
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-eval-key")

    class FakeGemModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(
                text="Token checks happen in `validate_session_token` (auth/session.py:22-28)."
            )

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=FakeGemModels()))

    gem_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["auto"],
        top_k=4,
        evaluate_answers=True,
        provider="gemini",
    )
    assert gem_run["llm_evaluated"] is True
    assert gem_run["llm_provider"] == "gemini"
    assert gem_run["llm_status"] == "completed"
    assert gem_run["llm_success_count"] == 2
    assert gem_run["llm_error_count"] == 0
    assert gem_run["strategies"][0]["answer_faithfulness"] is not None
    assert gem_run["strategies"][0]["citation_accuracy"] == 1.0

    # 2. Anthropic faithfulness evaluation
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-ant-eval-key")

    class FakeAntMessages:
        def create(self, **_kwargs):
            return SimpleNamespace(
                content=[SimpleNamespace(text="Checked in `validate_session_token` (auth/session.py:22-28).")]
            )

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        SimpleNamespace(Anthropic=lambda **_kw: SimpleNamespace(messages=FakeAntMessages())),
    )

    ant_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["auto"],
        top_k=4,
        evaluate_answers=True,
        provider="anthropic",
    )
    assert ant_run["llm_provider"] == "anthropic"
    assert ant_run["llm_status"] == "completed"
    assert ant_run["llm_success_count"] == 2
    assert ant_run["llm_error_count"] == 0


def test_eval_rate_limit_partial_and_full_errors_keep_null_scores_without_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, store, chunks, dataset = _prepare_eval_index(tmp_path, monkeypatch)

    secret = "gemini-secret-eval-token-999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    call_count = 0

    class PartialRateLimitModels:
        def generate_content(self, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return SimpleNamespace(text="Grounded in `validate_session_token` (auth/session.py:22-28).")
            raise genai_errors.APIError(
                429,
                {"error": {"message": f"RESOURCE_EXHAUSTED with {secret}", "status": "RESOURCE_EXHAUSTED"}},
            )

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=PartialRateLimitModels()))

    partial_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["auto"],
        top_k=4,
        evaluate_answers=True,
        provider="gemini",
    )
    # Exactly 1 LLM call per case (2 cases -> 2 calls; zero automatic retries!)
    assert call_count == 2
    assert partial_run["llm_status"] == "partial_error"
    assert partial_run["llm_success_count"] == 1
    assert partial_run["llm_error_count"] == 1
    assert partial_run["strategies"][0]["cases"][1]["answer_faithfulness"] is None
    assert partial_run["strategies"][0]["cases"][1]["citation_accuracy"] is None
    assert partial_run["strategies"][0]["cases"][1]["llm_error"] is not None
    assert secret not in str(partial_run)

    # Generic provider API error on all cases -> null strategy scores + secret redacted
    class FailingModels:
        def generate_content(self, **_kwargs):
            raise genai_errors.APIError(
                500,
                {"error": {"message": f"Upstream failure {secret}", "status": "INTERNAL"}},
            )

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=FailingModels()))
    fail_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["auto"],
        top_k=4,
        evaluate_answers=True,
        provider="gemini",
    )
    assert fail_run["llm_status"] == "error"
    assert fail_run["llm_success_count"] == 0
    assert fail_run["llm_error_count"] == 2
    assert fail_run["strategies"][0]["answer_faithfulness"] is None
    assert fail_run["strategies"][0]["citation_accuracy"] is None
    assert secret not in str(load_eval_runs(persist_dir))


def test_eval_skips_llm_when_no_chunks_retrieved_and_distinct_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, store, chunks, dataset = _prepare_eval_index(tmp_path, monkeypatch)

    # 1. Disabled note
    disabled_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["bm25"],
        top_k=4,
        evaluate_answers=False,
    )
    assert disabled_run["llm_status"] == "disabled"
    assert "disabled" in disabled_run["llm_note"].lower()

    # 2. No API key note when evaluate_answers=True for explicit provider="gemini" without key
    no_key_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["bm25"],
        top_k=4,
        evaluate_answers=True,
        provider="gemini",
    )
    assert no_key_run["llm_status"] == "no_api_key"
    assert "no api key" in no_key_run["llm_note"].lower()

    # 3. Empty retrieval hits under bm25 -> skip LLM call without counting error
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-key")
    llm_calls = 0

    class CountingModels:
        def generate_content(self, **_kwargs):
            nonlocal llm_calls
            llm_calls += 1
            return SimpleNamespace(text="Answer")

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=CountingModels()))

    empty_hit_dataset = [
        {
            "id": "miss-1",
            "category": "conceptual",
            "question": "zzzzzz_nonexistent_token_xyz",
            "expected_symbols": ["NonExistentSymbol"],
            "expected_files": ["none.py"],
        }
    ]
    skipped_run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=empty_hit_dataset,
        strategies=["bm25"],
        top_k=4,
        evaluate_answers=True,
        provider="gemini",
    )
    assert llm_calls == 0
    assert skipped_run["llm_skipped_count"] == 1
    assert skipped_run["llm_error_count"] == 0
    assert skipped_run["strategies"][0]["answer_faithfulness"] is None


def test_api_eval_run_forwards_explicit_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    persist_dir, _store, _chunks, dataset = _prepare_eval_index(tmp_path, monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-api-eval-gem")

    class FakeGemModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(text="Validated via `validate_session_token` (auth/session.py:22-28).")

    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace(models=FakeGemModels()))

    client = TestClient(app)

    gem_res = client.post(
        "/api/eval/run",
        json={
            "persist_dir": str(persist_dir),
            "strategies": ["auto"],
            "top_k": 4,
            "evaluate_answers": True,
            "provider": "gemini",
            "custom_cases": dataset,
        },
    )
    assert gem_res.status_code == 200
    gbody = gem_res.json()
    assert gbody["llm_provider"] == "gemini"
    assert gbody["llm_status"] == "completed"
    assert gbody["llm_success_count"] == 2

    ro_res = client.post(
        "/api/eval/run",
        json={
            "persist_dir": str(persist_dir),
            "strategies": ["auto"],
            "top_k": 4,
            "evaluate_answers": True,
            "provider": "retrieval_only",
            "custom_cases": dataset,
        },
    )
    assert ro_res.status_code == 200
    rbody = ro_res.json()
    assert rbody["llm_provider"] == "retrieval_only"
    assert rbody["llm_status"] == "disabled"
    assert rbody["llm_evaluated"] is False
