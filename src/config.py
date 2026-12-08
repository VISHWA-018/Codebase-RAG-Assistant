"""
Centralized configuration, environment loading, LLM provider resolution,
and path-security helpers for CodeMind AI.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

# Load .env once at module import time (does not override already-exported env vars)
load_dotenv()

DEFAULT_PERSIST_DIR = "./chroma_db"
CLONED_REPOS_DIR = Path("./_cloned_repos")

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
SUPPORTED_LLM_PROVIDERS = ("anthropic", "gemini", "retrieval_only")

_SAFE_GIT_SCHEMES = {"https", "http", "ssh", "git"}
_SSH_SCP_PATTERN = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:[A-Za-z0-9._/-]+(?:\.git)?$")

# Sensitive OS/system directories we never allow as persist_dir or repo_path
_BLOCKED_SYSTEM_PREFIXES = (
    "/etc",
    "/bin",
    "/sbin",
    "/usr",
    "/var",
    "/proc",
    "/sys",
    "C:\\Windows",
    "C:\\Program Files",
    "C:\\Program Files (x86)",
)


def reload_env() -> None:
    """Reload environment variables from .env if present."""
    load_dotenv(override=False)


def resolve_llm_provider(provider: str | None = None) -> str:
    """
    Resolve the active LLM synthesis provider using the strict precedence order:
      1. Explicit `provider` argument
      2. `LLM_PROVIDER` environment variable
      3. `anthropic` if `ANTHROPIC_API_KEY` is configured
      4. `gemini` if `GEMINI_API_KEY` is configured
      5. `retrieval_only` if no provider is configured
    """
    if provider is not None and provider.strip():
        normalized = provider.strip().lower()
        if normalized not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM provider '{provider}'. Supported providers: {', '.join(SUPPORTED_LLM_PROVIDERS)}"
            )
        return normalized

    env_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if env_provider:
        if env_provider not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{env_provider}'. Supported providers: {', '.join(SUPPORTED_LLM_PROVIDERS)}"
            )
        return env_provider

    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    return "retrieval_only"


def get_default_model_for_provider(provider: str) -> str:
    """Return the configured default model identifier for the given provider."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    if normalized == "anthropic":
        return os.getenv("DEFAULT_LLM_MODEL", "").strip() or DEFAULT_ANTHROPIC_MODEL
    if normalized == "retrieval_only":
        return "retrieval_only"
    raise ValueError(f"Unsupported LLM provider '{provider}'.")


def is_llm_configured(provider: str | None = None) -> bool:
    """Return True if the resolved provider has credentials to perform LLM synthesis."""
    resolved = resolve_llm_provider(provider)
    if resolved == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    if resolved == "gemini":
        return bool(os.getenv("GEMINI_API_KEY", "").strip())
    return False


def _check_no_null_bytes(value: str, label: str) -> None:
    if "\x00" in value:
        raise ValueError(f"Invalid {label}: null byte detected")


def _check_not_system_path(resolved: Path, label: str) -> None:
    resolved_str = str(resolved)
    for prefix in _BLOCKED_SYSTEM_PREFIXES:
        norm_prefix = str(Path(prefix))
        if resolved_str.lower() == norm_prefix.lower() or resolved_str.lower().startswith(norm_prefix.lower() + os.sep):
            raise ValueError(f"Access to system directory is not allowed for {label}: {resolved}")


def validate_persist_dir(persist_dir_str: str) -> Path:
    """Validate and resolve a persistence directory path safely."""
    if not persist_dir_str or not persist_dir_str.strip():
        raise ValueError("persist_dir must not be empty")
    _check_no_null_bytes(persist_dir_str, "persist_dir")
    resolved = Path(persist_dir_str.strip()).resolve()
    _check_not_system_path(resolved, "persist_dir")
    return resolved


def validate_repo_path(repo_path_str: str) -> Path:
    """Validate and resolve a local repository path safely."""
    if not repo_path_str or not repo_path_str.strip():
        raise ValueError("repo_path must not be empty")
    _check_no_null_bytes(repo_path_str, "repo_path")
    resolved = Path(repo_path_str.strip()).resolve()
    _check_not_system_path(resolved, "repo_path")
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"Repository path does not exist or is not a directory: {repo_path_str}")
    return resolved


def safe_resolve_subpath(root: Path, relative_path: str) -> Path:
    """Resolve a relative file path inside `root`, preventing path traversal."""
    if not relative_path or not relative_path.strip():
        raise ValueError("file_path must not be empty")
    _check_no_null_bytes(relative_path, "file_path")
    clean_rel = relative_path.strip().lstrip("/\\")
    root_resolved = root.resolve()
    candidate = (root_resolved / clean_rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal detected for file_path: {relative_path}") from exc
    return candidate


def validate_git_url(git_url: str) -> str:
    """Validate a Git repository URL to prevent command/option injection and unsafe schemes."""
    if not git_url or not git_url.strip():
        raise ValueError("repo_url must not be empty")
    url = git_url.strip()
    _check_no_null_bytes(url, "repo_url")
    if url.startswith("-"):
        raise ValueError("Invalid repo_url: URLs starting with '-' are not allowed")

    if _SSH_SCP_PATTERN.match(url):
        return url

    parsed = urlparse(url)
    if parsed.scheme.lower() not in _SAFE_GIT_SCHEMES or not parsed.netloc:
        raise ValueError(
            "Unsupported or invalid Git URL. Use https://, http://, ssh://, or git@host:org/repo.git"
        )
    repo_name = parsed.path.rstrip("/").split("/")[-1].removesuffix(".git")
    if not repo_name or repo_name in (".", ".."):
        raise ValueError("Invalid repository name in Git URL")
    return url


def mask_secret(value: str | None) -> str:
    """Return a masked representation of an API key for safe UI display."""
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def get_runtime_settings() -> dict:
    """Return non-sensitive runtime configuration summary."""
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    try:
        active_provider = resolve_llm_provider()
    except ValueError:
        active_provider = "retrieval_only"

    return {
        "embedding_backend": os.getenv("EMBEDDING_BACKEND", "local").lower(),
        "local_embedding_model": os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        "openai_embedding_model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        "llm_provider": active_provider,
        "anthropic_configured": bool(anthropic_key),
        "anthropic_key_masked": mask_secret(anthropic_key),
        "gemini_configured": bool(gemini_key),
        "gemini_key_masked": mask_secret(gemini_key),
        "gemini_model": os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL,
        "openai_configured": bool(openai_key),
        "openai_key_masked": mask_secret(openai_key),
        "default_llm_model": os.getenv("DEFAULT_LLM_MODEL", DEFAULT_ANTHROPIC_MODEL),
    }
