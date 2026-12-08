"""
Mocked unit tests for multi-provider LLM synthesis (Gemini, Anthropic, Retrieval Only).

No live API calls are made; SDK clients are mocked via monkeypatch.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_llm_provider
from src.synthesis.llm import (
    SYSTEM_PROMPT,
    EmptyResponseError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    ProviderAPIError,
    RateLimitError,
    synthesize_answer,
)


def _sample_chunks() -> list[dict]:
    return [
        {
            "id": "chunk-1",
            "code": "def validate_session_token(token: str) -> bool:\n    return bool(token)",
            "metadata": {
                "file_path": "auth/session.py",
                "start_line": 22,
                "end_line": 28,
                "symbol_path": "SessionManager.validate_session_token",
                "language": "python",
                "docstring": "Validate a session token.",
            },
        }
    ]


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "DEFAULT_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_provider_resolution_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    assert resolve_llm_provider() == "retrieval_only"

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-key")
    assert resolve_llm_provider() == "gemini"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-ant-key")
    assert resolve_llm_provider() == "anthropic"

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert resolve_llm_provider() == "gemini"

    assert resolve_llm_provider("anthropic") == "anthropic"
    assert resolve_llm_provider("retrieval_only") == "retrieval_only"

    with pytest.raises(ValueError):
        resolve_llm_provider("ollama")


def test_gemini_synthesis_passes_system_instruction_chunks_and_preserves_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-secret-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    captured: dict = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                text="Token validation checks truthiness in (auth/session.py:22-28)."
            )

    class FakeClient:
        def __init__(self, *, api_key=None, **_kwargs):
            captured["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setattr("google.genai.Client", FakeClient)

    answer = synthesize_answer("How are session tokens validated?", _sample_chunks())

    assert captured["api_key"] == "test-gemini-secret-key"
    assert captured["model"] == "gemini-2.5-flash"
    assert captured["config"].system_instruction == SYSTEM_PROMPT
    assert "[auth/session.py:22-28] SessionManager.validate_session_token" in captured["contents"]
    assert "def validate_session_token" in captured["contents"]
    assert "(auth/session.py:22-28)" in answer


def test_gemini_model_selection_default_env_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    seen_models: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            seen_models.append(model)
            return SimpleNamespace(text="Grounded answer (auth/session.py:22-28).")

    class FakeClient:
        def __init__(self, *, api_key=None, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("google.genai.Client", FakeClient)

    # 1. Default model when GEMINI_MODEL is unset -> gemini-2.5-flash
    synthesize_answer("q1", _sample_chunks(), provider="gemini")
    # 2. GEMINI_MODEL env override
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    synthesize_answer("q2", _sample_chunks(), provider="gemini")
    # 3. Explicit model argument override
    synthesize_answer("q3", _sample_chunks(), model="gemini-2.0-flash", provider="gemini")

    assert seen_models == ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]


def test_gemini_missing_api_key_raises_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)

    with pytest.raises(MissingAPIKeyError):
        synthesize_answer("Explain auth", _sample_chunks(), provider="gemini")


def test_gemini_invalid_api_key_redacts_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    secret = "fake-secret-key-999999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    class FakeModels:
        def generate_content(self, **_kwargs):
            raise genai_errors.APIError(
                401,
                {"error": {"message": f"API_KEY_INVALID for {secret}", "status": "UNAUTHENTICATED"}},
            )

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("google.genai.Client", FakeClient)

    with pytest.raises(InvalidAPIKeyError) as exc_info:
        synthesize_answer("Explain auth", _sample_chunks(), provider="gemini")
    assert secret not in str(exc_info.value)


def test_gemini_rate_limit_and_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    secret = "fake-secret-rate-limit-123"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    class RateLimitedModels:
        def generate_content(self, **_kwargs):
            raise genai_errors.APIError(
                429,
                {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
            )

    class RateLimitedClient:
        def __init__(self, **_kwargs):
            self.models = RateLimitedModels()

    monkeypatch.setattr("google.genai.Client", RateLimitedClient)

    with pytest.raises(RateLimitError):
        synthesize_answer("Explain auth", _sample_chunks(), provider="gemini")

    class FailingModels:
        def generate_content(self, **_kwargs):
            raise genai_errors.APIError(
                500,
                {"error": {"message": f"Internal error using {secret}", "status": "INTERNAL"}},
            )

    class FailingClient:
        def __init__(self, **_kwargs):
            self.models = FailingModels()

    monkeypatch.setattr("google.genai.Client", FailingClient)

    with pytest.raises(ProviderAPIError) as exc_info:
        synthesize_answer("Explain auth", _sample_chunks(), provider="gemini")
    assert secret not in str(exc_info.value)


def test_gemini_empty_and_blocked_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-key")

    for empty_val in (None, "", "   "):
        class EmptyModels:
            def generate_content(self, **_kwargs):
                return SimpleNamespace(text=empty_val)

        class EmptyClient:
            def __init__(self, **_kwargs):
                self.models = EmptyModels()

        monkeypatch.setattr("google.genai.Client", EmptyClient)

        with pytest.raises(EmptyResponseError):
            synthesize_answer("Explain auth", _sample_chunks(), provider="gemini")


def test_anthropic_backward_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")

    captured: dict = {}

    class FakeMessages:
        def create(self, *, model, max_tokens, system, messages):
            captured["model"] = model
            captured["max_tokens"] = max_tokens
            captured["system"] = system
            captured["messages"] = messages
            return SimpleNamespace(content=[SimpleNamespace(text="Claude response (auth/session.py:22-28).")])

    class FakeAnthropic:
        def __init__(self, *, api_key=None):
            captured["api_key"] = api_key
            self.messages = FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeAnthropic))

    # Preserve existing positional/keyword signature: synthesize_answer(question, chunks, model=...)
    answer = synthesize_answer("Explain validate_session_token", _sample_chunks(), model="claude-sonnet-4-6")

    assert captured["api_key"] == "fake-anthropic-key"
    assert captured["model"] == "claude-sonnet-4-6"
    assert captured["system"] == SYSTEM_PROMPT
    assert "[auth/session.py:22-28]" in captured["messages"][0]["content"]
    assert "(auth/session.py:22-28)" in answer


def test_retrieval_only_does_not_initialize_any_llm_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("LLM client should not be initialized in retrieval_only mode")

    monkeypatch.setattr("google.genai.Client", fail_if_called)
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=fail_if_called))

    # 1. Explicit no_llm=True even if keys are set
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-ant-key")
    res_no_llm = synthesize_answer("Explain auth", _sample_chunks(), no_llm=True)
    assert "auth/session.py:22-28" in res_no_llm
    assert "SessionManager.validate_session_token" in res_no_llm

    # 2. Explicit retrieval_only provider
    res_explicit = synthesize_answer("Explain auth", _sample_chunks(), provider="retrieval_only")
    assert "auth/session.py:22-28" in res_explicit

    # 3. Auto-fallback to retrieval_only when no keys are configured
    _clear_llm_env(monkeypatch)
    res_fallback = synthesize_answer("Explain auth", _sample_chunks())
    assert "auth/session.py:22-28" in res_fallback
