"""
Ingestion: clone (or reuse a local) repository and enumerate source files
that have a registered language config.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.parsing.language_registry import get_language_for_file

DEFAULT_IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", ".mypy_cache", ".pytest_cache", "vendor",
    "target", ".next", "coverage",
}


@dataclass
class SourceFile:
    repo: str
    file_path: str        # path relative to repo root, used in metadata/citations
    absolute_path: Path
    language: str


def clone_repo(git_url: str, dest_dir: Path) -> Path:
    """Shallow-clone a GitHub repo into dest_dir. Returns the local repo path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo_name = git_url.rstrip("/").split("/")[-1].removesuffix(".git")
    repo_path = dest_dir / repo_name
    if not repo_path.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", git_url, str(repo_path)],
            check=True,
        )
    return repo_path


def iter_source_files(repo_root: Path, repo_name: str) -> list[SourceFile]:
    """Walk a local repo path and return every file with a supported language."""
    results: list[SourceFile] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in DEFAULT_IGNORE_DIRS for part in path.parts):
            continue
        language = get_language_for_file(path.name)
        if language is None:
            continue
        rel_path = path.relative_to(repo_root).as_posix()
        results.append(SourceFile(
            repo=repo_name,
            file_path=rel_path,
            absolute_path=path,
            language=language,
        ))
    return results


def get_current_commit_sha(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"
