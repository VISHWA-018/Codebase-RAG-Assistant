"""
Synthesis: turn retrieved AST chunks + the user's question into a grounded answer.

Supports multiple LLM providers:
  - `anthropic` (Claude)
  - `gemini` (Google Gemini via the official `google-genai` SDK)
  - `retrieval_only` (returns formatted retrieved AST chunks without LLM calls)

Every provider uses the same `SYSTEM_PROMPT` and `_format_chunks_for_prompt()`
so file-path and line-number citations are preserved consistently.
"""

from __future__ import annotations

import os

from src.config import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_GEMINI_MODEL,
    get_default_model_for_provider,
    resolve_llm_provider,
)

SYSTEM_PROMPT = """You are a senior engineer explaining a codebase to a teammate.
You will be given the developer's question and a set of retrieved code chunks,
each labeled with its file path and line range.

Rules:
- Ground every factual claim in the provided chunks. Cite the file and line
  range for each claim, like: (src/auth/session.py:22-28)
- If you are inferring intent rather than describing what the code literally
  does, say so explicitly ("This appears to be intended for...").
- If the retrieved chunks are insufficient to answer confidently, say so
  instead of guessing.
- When explaining a flow across multiple functions, present it in call order
  if that information is available, not in retrieval-score order.
- Be concise. Prefer a short explanation plus the key code reference over a
  long essay.
"""


class LLMProviderError(RuntimeError):
    """Base error for LLM synthesis failures."""


class MissingAPIKeyError(LLMProviderError):
    """Raised when the selected provider's API key is missing."""


class InvalidAPIKeyError(LLMProviderError):
    """Raised when the provider rejects the configured API key."""


class RateLimitError(LLMProviderError):
    """Raised when the provider throttles requests (HTTP 429 / RESOURCE_EXHAUSTED)."""


class EmptyResponseError(LLMProviderError):
    """Raised when the provider returns an empty or blocked response."""


class ProviderAPIError(LLMProviderError):
    """Raised when the provider API returns an unexpected error."""


def _sanitize_error_text(message: str, *secrets: str) -> str:
    """Redact any secret tokens before surfacing an error message."""
    sanitized = message
    for secret in secrets:
        if secret and secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _format_chunks_for_prompt(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        meta = c["metadata"]
        header = f"[{meta['file_path']}:{meta['start_line']}-{meta['end_line']}] {meta.get('symbol_path', '')}"
        doc = f"\n# {meta['docstring']}" if meta.get("docstring") else ""
        blocks.append(f"{header}{doc}\n```{meta.get('language', '')}\n{c['code']}\n```")
    return "\n\n".join(blocks)


def _build_user_message(question: str, retrieved_chunks: list[dict]) -> str:
    context_block = _format_chunks_for_prompt(retrieved_chunks)
    return f"""Question: {question}

Retrieved code chunks:

{context_block}

Answer the question using only the chunks above."""


def _format_retrieval_only_answer(retrieved_chunks: list[dict]) -> str:
    """Format retrieved AST chunks with file:line citations without initializing any LLM client."""
    if not retrieved_chunks:
        return "Retrieval-only mode: no matching code chunks were found."

    lines = [
        f"Retrieval-only mode: returning **{len(retrieved_chunks)}** retrieved AST chunk(s) with source citations.",
        "",
    ]
    for idx, c in enumerate(retrieved_chunks, 1):
        meta = c.get("metadata", {})
        file_path = meta.get("file_path", "unknown")
        start_line = meta.get("start_line", 1)
        end_line = meta.get("end_line", start_line)
        symbol_path = meta.get("symbol_path", "")
        lang = meta.get("language", "")
        lines.append(
            f"**Chunk #{idx}**: `({file_path}:{start_line}-{end_line})` `{symbol_path}`\n"
            f"```{lang}\n{c.get('code', '')}\n```"
        )
    return "\n\n".join(lines)


def _call_anthropic(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    max_tokens: int = 1024,
) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise MissingAPIKeyError("ANTHROPIC_API_KEY is not set.")

    import anthropic

    selected_model = (model or "").strip() or os.getenv("DEFAULT_LLM_MODEL", "").strip() or DEFAULT_ANTHROPIC_MODEL

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=selected_model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
    except LLMProviderError:
        raise
    except Exception as exc:
        err_str = _sanitize_error_text(str(exc), api_key)
        lowered = err_str.lower()
        status = getattr(exc, "status_code", None)
        if status == 429 or "rate limit" in lowered or "429" in lowered:
            raise RateLimitError(f"Anthropic rate limit exceeded: {err_str}") from exc
        if status in (401, 403) or "authentication" in lowered or "invalid x-api-key" in lowered:
            raise InvalidAPIKeyError("Anthropic rejected the configured ANTHROPIC_API_KEY.") from exc
        raise ProviderAPIError(f"Anthropic API error: {err_str}") from exc

    text = "".join(block.text for block in getattr(response, "content", []) if hasattr(block, "text"))
    if not text.strip():
        raise EmptyResponseError("Anthropic returned an empty response.")
    return text


def _call_gemini(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    max_tokens: int = 1024,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise MissingAPIKeyError("GEMINI_API_KEY is not set.")

    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types

    selected_model = (model or "").strip() or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=selected_model,
            contents=user_message,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_tokens,
            ),
        )
    except LLMProviderError:
        raise
    except genai_errors.APIError as exc:
        code = getattr(exc, "code", None)
        err_str = _sanitize_error_text(str(exc), api_key)
        lowered = err_str.lower()
        if code == 429 or "resource_exhausted" in lowered or "rate limit" in lowered or "quota" in lowered:
            raise RateLimitError("Gemini API rate limit exceeded (429 / RESOURCE_EXHAUSTED). Please retry later.") from exc
        if code in (401, 403) or "api_key_invalid" in lowered or "invalid api key" in lowered or "permission_denied" in lowered:
            raise InvalidAPIKeyError("Gemini API rejected the configured GEMINI_API_KEY.") from exc
        raise ProviderAPIError(f"Gemini API error (status {code}): {err_str}") from exc
    except Exception as exc:
        err_str = _sanitize_error_text(str(exc), api_key)
        lowered = err_str.lower()
        if "429" in lowered or "resource_exhausted" in lowered or "rate limit" in lowered:
            raise RateLimitError("Gemini API rate limit exceeded (429 / RESOURCE_EXHAUSTED). Please retry later.") from exc
        if "401" in lowered or "403" in lowered or "api_key_invalid" in lowered or "invalid api key" in lowered:
            raise InvalidAPIKeyError("Gemini API rejected the configured GEMINI_API_KEY.") from exc
        raise ProviderAPIError(f"Gemini synthesis failed: {err_str}") from exc

    text = getattr(response, "text", None)
    if text is None or not str(text).strip():
        raise EmptyResponseError("Gemini returned an empty or safety-blocked response.")
    return str(text)


def generate_text(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    provider: str | None = None,
    max_tokens: int = 1024,
) -> str:
    """Shared provider-aware text generation helper for secondary LLM callers."""
    resolved_provider = resolve_llm_provider(provider)
    if resolved_provider == "retrieval_only":
        raise MissingAPIKeyError("No LLM provider is configured (resolved to retrieval_only).")
    selected_model = (model or "").strip() or get_default_model_for_provider(resolved_provider)
    if resolved_provider == "gemini":
        return _call_gemini(system_prompt, user_message, model=selected_model, max_tokens=max_tokens)
    if resolved_provider == "anthropic":
        return _call_anthropic(system_prompt, user_message, model=selected_model, max_tokens=max_tokens)
    raise ValueError(f"Unsupported LLM provider '{resolved_provider}'.")


def _synthesize_with_anthropic(
    question: str,
    retrieved_chunks: list[dict],
    model: str | None = None,
) -> str:
    return _call_anthropic(SYSTEM_PROMPT, _build_user_message(question, retrieved_chunks), model=model)


def _synthesize_with_gemini(
    question: str,
    retrieved_chunks: list[dict],
    model: str | None = None,
) -> str:
    return _call_gemini(SYSTEM_PROMPT, _build_user_message(question, retrieved_chunks), model=model)


def synthesize_answer(
    question: str,
    retrieved_chunks: list[dict],
    model: str | None = None,
    provider: str | None = None,
    no_llm: bool = False,
) -> str:
    """
    Synthesize a grounded answer from retrieved AST chunks using the resolved provider.
    Preserves backward compatibility with `synthesize_answer(question, chunks, model=...)`.
    """
    if no_llm:
        return _format_retrieval_only_answer(retrieved_chunks)

    resolved_provider = resolve_llm_provider(provider)
    if resolved_provider == "retrieval_only":
        return _format_retrieval_only_answer(retrieved_chunks)

    selected_model = (model or "").strip() or get_default_model_for_provider(resolved_provider)
    if resolved_provider == "gemini":
        return _synthesize_with_gemini(question, retrieved_chunks, model=selected_model)
    if resolved_provider == "anthropic":
        return _synthesize_with_anthropic(question, retrieved_chunks, model=selected_model)

    raise ValueError(f"Unsupported LLM provider '{resolved_provider}'.")


def explain_code_target(
    target_label: str,
    chunks: list[dict],
    model: str | None = None,
    provider: str | None = None,
    no_llm: bool = False,
) -> str:
    """Generate a structured explanation for a selected file/symbol."""
    question = (
        f"Explain `{target_label}` in detail: its responsibilities, inputs/outputs, "
        f"key control flow, dependencies, and any potential edge cases."
    )
    return synthesize_answer(question, chunks, model=model, provider=provider, no_llm=no_llm)
