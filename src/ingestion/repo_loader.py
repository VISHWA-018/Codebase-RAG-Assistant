"""
Ingestion: clone (or reuse a local) repository, enumerate source files
that have a registered language config, compute content hashes, and
inspect git changes for incremental indexing.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.config import validate_git_url
from src.parsing.language_registry import get_language_for_file

DEFAULT_IGNORE_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    "vendor",
    "target",
    ".next",
    "coverage",
    "chroma_db",
    "_cloned_repos",
    "test_chroma_db",
}


@dataclass
class SourceFile:
    repo: str
    file_path: str        # path relative to repo root, used in metadata/citations
    absolute_path: Path
    language: str
    sha256: str = ""


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(65536)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def clone_repo(git_url: str, dest_dir: Path) -> Path:
    """Shallow-clone a Git repository into dest_dir safely. Returns the local repo path."""
    safe_url = validate_git_url(git_url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo_name = safe_url.rstrip("/").split("/")[-1].removesuffix(".git")
    if not repo_name or repo_name in (".", ".."):
        raise ValueError(f"Unsafe repository name derived from URL: {safe_url}")
    repo_path = (dest_dir / repo_name).resolve()
    dest_resolved = dest_dir.resolve()
    try:
        repo_path.relative_to(dest_resolved)
    except ValueError as exc:
        raise ValueError("Unsafe clone destination path") from exc

    if not repo_path.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--", safe_url, str(repo_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    return repo_path


def iter_source_files(repo_root: Path, repo_name: str, with_hashes: bool = False) -> list[SourceFile]:
    """Walk a local repo path and return every file with a supported language."""
    results: list[SourceFile] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if any(part in DEFAULT_IGNORE_DIRS for part in rel.parts):
            continue
        language = get_language_for_file(path.name)
        if language is None:
            continue
        rel_path = rel.as_posix()
        digest = compute_file_hash(path) if with_hashes else ""
        results.append(
            SourceFile(
                repo=repo_name,
                file_path=rel_path,
                absolute_path=path,
                language=language,
                sha256=digest,
            )
        )
    return results


def get_current_commit_sha(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def get_git_changed_files(repo_root: Path, since_commit: str) -> dict[str, set[str]] | None:
    """
    Return added/modified/deleted relative paths since `since_commit` using git diff,
    or None if git history is unavailable or `since_commit` is unknown.
    """
    if not since_commit or since_commit == "unknown":
        return None
    if not (repo_root / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-status", since_commit, "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        added: set[str] = set()
        modified: set[str] = set()
        deleted: set[str] = set()
        for line in out.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            status = parts[0].strip()
            if status.startswith("R") and len(parts) >= 3:
                deleted.add(parts[1].strip().replace("\\", "/"))
                added.add(parts[2].strip().replace("\\", "/"))
            elif status == "A":
                added.add(parts[1].strip().replace("\\", "/"))
            elif status == "D":
                deleted.add(parts[1].strip().replace("\\", "/"))
            else:
                modified.add(parts[1].strip().replace("\\", "/"))

        # Also include untracked / unstaged local changes
        status_out = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in status_out.stdout.splitlines():
            if len(line) < 4:
                continue
            code = line[:2]
            fpath = line[3:].strip().replace("\\", "/")
            if "D" in code:
                deleted.add(fpath)
            elif "?" in code or "A" in code:
                added.add(fpath)
            else:
                modified.add(fpath)

        return {"added": added, "modified": modified, "deleted": deleted}
    except Exception:
        return None
