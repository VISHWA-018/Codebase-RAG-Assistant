"""
Safe ZIP repository upload & extraction module (Render-compatible).

Validates uploaded `.zip` archives, enforces upload and extraction size/count
limits, prevents ZIP Slip / path traversal / absolute paths / unsafe symlinks,
filters out ignored directories and compiled/binary artifacts, and identifies
the extracted repository root cleanly.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from src.ingestion.repo_loader import DEFAULT_IGNORE_DIRS, iter_source_files

MAX_ZIP_UPLOAD_BYTES = int(os.getenv("MAX_ZIP_UPLOAD_BYTES", str(25 * 1024 * 1024)))      # 25 MB
MAX_ZIP_EXTRACTED_BYTES = int(os.getenv("MAX_ZIP_EXTRACTED_BYTES", str(80 * 1024 * 1024)))  # 80 MB
MAX_ZIP_FILES = int(os.getenv("MAX_ZIP_FILES", "2000"))
MAX_SINGLE_ENTRY_BYTES = int(os.getenv("MAX_SINGLE_ENTRY_BYTES", str(2 * 1024 * 1024)))   # 2 MB

IGNORED_COMPILED_OR_BINARY_EXTS = {
    ".pyc", ".pyo", ".pyd", ".class", ".jar", ".war", ".ear",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".obj",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svg",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".wav", ".wasm",
    ".sqlite", ".sqlite3", ".db", ".pkl",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class ZipUploadError(ValueError):
    """Raised when an uploaded ZIP file fails validation or safety checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ExtractedZipRepo:
    temp_dir: Path
    repo_root: Path
    repo_name: str
    files_extracted: int
    files_discovered: int
    total_extracted_bytes: int


def sanitize_repo_name(raw_name: str | None, fallback: str = "uploaded-repo") -> str:
    cleaned = (raw_name or "").strip()
    if cleaned.lower().endswith(".zip"):
        cleaned = cleaned[:-4]
    cleaned = _SAFE_NAME_RE.sub("-", cleaned).strip("-.")
    return cleaned or fallback


def _validate_zip_entry_path(raw_name: str) -> PurePosixPath:
    """Validate a ZIP member path against ZIP Slip, traversal, and absolute paths."""
    if not raw_name or "\x00" in raw_name:
        raise ZipUploadError("ZIP archive contains an invalid entry name.")

    if raw_name.startswith(("/", "\\")) or _DRIVE_PREFIX_RE.match(raw_name):
        raise ZipUploadError(f"Unsafe absolute path in ZIP archive: {raw_name}")

    posix_str = raw_name.replace("\\", "/")
    pure = PurePosixPath(posix_str)
    if pure.is_absolute() or ".." in pure.parts:
        raise ZipUploadError(f"Path traversal detected in ZIP entry: {raw_name}")

    clean_parts = [p for p in pure.parts if p not in ("", ".")]
    if not clean_parts:
        raise ZipUploadError(f"Invalid empty path in ZIP entry: {raw_name}")
    return PurePosixPath(*clean_parts)


def _is_symlink_entry(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return stat.S_ISLNK(mode)


def _should_skip_entry(rel_pure: PurePosixPath) -> bool:
    """Skip ignored directories and compiled/binary artifacts during extraction."""
    if any(part in DEFAULT_IGNORE_DIRS for part in rel_pure.parts[:-1]):
        return True
    name_lower = rel_pure.name.lower()
    if any(name_lower.endswith(ext) for ext in IGNORED_COMPILED_OR_BINARY_EXTS):
        return True
    return False


def _resolve_repo_root(extract_root: Path, default_name: str) -> tuple[Path, str]:
    """
    Detect single wrapper directory (common in GitHub/IDE ZIP exports)
    and return `(repo_root, repo_name)`.
    """
    children = [
        p for p in extract_root.iterdir()
        if p.name not in ("__MACOSX", ".DS_Store")
    ]
    if len(children) == 1 and children[0].is_dir():
        wrapper = children[0]
        return wrapper, sanitize_repo_name(wrapper.name, fallback=default_name)
    return extract_root, default_name


def save_upload_to_temp_zip(
    upload_file: Any,
    filename: str | None,
    max_upload_bytes: int | None = None,
) -> tuple[Path, Path]:
    """
    Stream an uploaded file to a unique temporary directory while enforcing
    `.zip` extension and `max_upload_bytes`. Returns `(temp_dir, zip_path)`.
    """
    limit_bytes = MAX_ZIP_UPLOAD_BYTES if max_upload_bytes is None else max_upload_bytes
    if not filename or not filename.strip().lower().endswith(".zip"):
        raise ZipUploadError("Only .zip archive files are supported.", status_code=400)

    temp_dir = Path(tempfile.mkdtemp(prefix="codemind_zip_"))
    zip_path = temp_dir / "upload.zip"
    total_written = 0

    try:
        file_obj = upload_file.file if hasattr(upload_file, "file") else upload_file
        if hasattr(file_obj, "seek"):
            try:
                file_obj.seek(0)
            except Exception:
                pass
        with open(zip_path, "wb") as out:
            while True:
                chunk = file_obj.read(65536)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > limit_bytes:
                    raise ZipUploadError(
                        f"Uploaded ZIP exceeds maximum allowed size of {max(1, limit_bytes // (1024 * 1024))} MB.",
                        status_code=413,
                    )
                out.write(chunk)

        if total_written == 0:
            raise ZipUploadError("Uploaded ZIP file is empty.", status_code=400)

        return temp_dir, zip_path
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def extract_zip_safely(
    zip_path: Path,
    temp_dir: Path,
    repo_name_hint: str | None = None,
    max_files: int | None = None,
    max_extracted_bytes: int | None = None,
    max_single_entry_bytes: int | None = None,
) -> ExtractedZipRepo:
    """
    Validate and safely extract `zip_path` into `temp_dir / 'repo'`.
    Prevents ZIP Slip, symlinks, absolute paths, and ZIP-bomb exhaustion.
    """
    limit_files = MAX_ZIP_FILES if max_files is None else max_files
    limit_extracted = MAX_ZIP_EXTRACTED_BYTES if max_extracted_bytes is None else max_extracted_bytes
    limit_single = MAX_SINGLE_ENTRY_BYTES if max_single_entry_bytes is None else max_single_entry_bytes

    if not zipfile.is_zipfile(zip_path):
        raise ZipUploadError("Uploaded file is not a valid ZIP archive.", status_code=400)

    extract_root = (temp_dir / "repo").resolve()
    extract_root.mkdir(parents=True, exist_ok=True)

    files_seen = 0
    files_extracted = 0
    total_bytes = 0

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            non_dir_infos = [i for i in infos if not i.is_dir()]
            if not non_dir_infos:
                raise ZipUploadError("ZIP archive is empty (contains no files).", status_code=400)

            for info in infos:
                if _is_symlink_entry(info):
                    raise ZipUploadError(
                        f"Unsafe symlink entry is not allowed in ZIP archive: {info.filename}",
                        status_code=400,
                    )

                rel_pure = _validate_zip_entry_path(info.filename)
                if info.is_dir():
                    continue

                files_seen += 1
                if files_seen > limit_files:
                    raise ZipUploadError(
                        f"ZIP archive exceeds maximum allowed file count ({limit_files}).",
                        status_code=400,
                    )

                if _should_skip_entry(rel_pure):
                    continue

                if info.file_size > limit_single:
                    # Skip huge single generated files safely without aborting valid repo
                    continue

                dest_path = (extract_root / Path(*rel_pure.parts)).resolve()
                try:
                    dest_path.relative_to(extract_root)
                except ValueError as exc:
                    raise ZipUploadError(
                        f"Path traversal blocked for ZIP entry: {info.filename}",
                        status_code=400,
                    ) from exc

                dest_path.parent.mkdir(parents=True, exist_ok=True)

                # Stream entry while counting actual uncompressed bytes (defends against spoofed headers)
                entry_bytes = 0
                with zf.open(info, "r") as src, open(dest_path, "wb") as dst:
                    while True:
                        buf = src.read(65536)
                        if not buf:
                            break
                        entry_bytes += len(buf)
                        total_bytes += len(buf)
                        if entry_bytes > limit_single:
                            raise ZipUploadError(
                                f"Entry '{info.filename}' exceeds single-file uncompressed limit.",
                                status_code=400,
                            )
                        if total_bytes > limit_extracted:
                            raise ZipUploadError(
                                f"Extracted ZIP content exceeds maximum allowed limit ({max(1, limit_extracted // (1024 * 1024))} MB).",
                                status_code=400,
                            )
                        dst.write(buf)
                files_extracted += 1

    except zipfile.BadZipFile as exc:
        raise ZipUploadError("Uploaded file is corrupted or not a valid ZIP archive.", status_code=400) from exc

    fallback_name = sanitize_repo_name(repo_name_hint, fallback="uploaded-repo")
    repo_root, resolved_name = _resolve_repo_root(extract_root, fallback_name)
    if repo_name_hint and repo_name_hint.strip():
        resolved_name = sanitize_repo_name(repo_name_hint, fallback=resolved_name)

    discovered = iter_source_files(repo_root, resolved_name, with_hashes=False, include_docs=True)
    return ExtractedZipRepo(
        temp_dir=temp_dir,
        repo_root=repo_root,
        repo_name=resolved_name,
        files_extracted=files_extracted,
        files_discovered=len(discovered),
        total_extracted_bytes=total_bytes,
    )


def cleanup_temp_dir(temp_dir: Path | None) -> None:
    """Safely remove a temporary upload/extraction directory."""
    if temp_dir is not None:
        shutil.rmtree(temp_dir, ignore_errors=True)
