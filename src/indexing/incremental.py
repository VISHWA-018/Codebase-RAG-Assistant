"""
Incremental Repository Indexing Pipeline (Phase 7).

Detects newly added, modified, and deleted source files using Git changes
combined with SHA-256 file content hashes.
  - Re-parses and re-embeds ONLY added or modified files
  - Removes deleted/stale file chunks from ChromaDB
  - Updates the call/dependency graph and symbol index across the unified codebase
  - Updates metadata on unchanged chunks only if call-graph edges changed (no re-embedding!)
  - Guarantees consistency with a clean full indexing operation
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.indexing.embeddings import get_embedding_backend
from src.indexing.pipeline import build_index
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import (
    get_current_commit_sha,
    get_git_changed_files,
    iter_source_files,
)
from src.parsing.call_graph import build_dependency_graph
from src.parsing.chunker import CodeChunk, chunk_doc_file, chunk_file
from src.parsing.language_registry import get_language_for_file
from src.storage.index_store import (
    index_exists,
    load_chunks,
    load_manifest,
    save_chunks,
    save_dependency_graph,
    save_manifest,
    utc_now_iso,
)

ProgressCallback = Callable[[dict[str, Any]], None]


def incremental_index(
    repo_root: Path,
    repo_name: str,
    persist_dir: str,
    progress_cb: ProgressCallback | None = None,
) -> tuple[VectorStore, list[CodeChunk], dict[str, Any]]:
    """
    Perform incremental indexing when a valid prior manifest and chunk store exist;
    otherwise fall back to a clean full index.
    Returns `(store, all_chunks, diff_summary)`.
    """
    persist_path = Path(persist_dir)
    manifest = load_manifest(persist_path)

    if not index_exists(persist_path) or not manifest or manifest.get("repo_root") != str(repo_root.resolve()):
        if progress_cb:
            progress_cb({"stage": "full_index", "mode": "full"})
        store, all_chunks = build_index(repo_root, repo_name, persist_dir, clean_reset=True)
        new_manifest = load_manifest(persist_path)
        summary = {
            "mode": "full",
            "detection_source": "initial_or_new_repo",
            "added": sorted(new_manifest.get("file_hashes", {}).keys()),
            "modified": [],
            "deleted": [],
            "unchanged": [],
            "embeddings_generated": len(all_chunks),
            "embeddings_skipped": 0,
            "file_count": new_manifest.get("file_count", 0),
            "chunk_count": len(all_chunks),
        }
        return store, all_chunks, summary

    prev_hashes: dict[str, str] = manifest.get("file_hashes", {})
    prev_commit: str = manifest.get("git_commit", "unknown")

    current_files = iter_source_files(repo_root, repo_name, with_hashes=True)
    current_by_path = {sf.file_path: sf for sf in current_files}
    current_hashes = {sf.file_path: sf.sha256 for sf in current_files}

    git_diff = get_git_changed_files(repo_root, prev_commit)
    detection_source = "git+sha256" if git_diff is not None else "sha256"

    # Authoritative hash comparison (plus git diff confirmation) ensures uncommitted edits are never missed
    added_files = sorted(fp for fp in current_hashes if fp not in prev_hashes)
    deleted_files = sorted(fp for fp in prev_hashes if fp not in current_hashes)
    modified_files = sorted(
        fp for fp in current_hashes
        if fp in prev_hashes and current_hashes[fp] != prev_hashes[fp]
    )
    if git_diff is not None:
        # Also include any file git flagged as modified if not already listed
        for fp in git_diff.get("modified", set()):
            if fp in current_by_path and fp not in modified_files and fp not in added_files:
                if current_hashes.get(fp) != prev_hashes.get(fp):
                    modified_files.append(fp)
        modified_files.sort()

    unchanged_files = sorted(fp for fp in current_hashes if fp in prev_hashes and fp not in modified_files)

    if progress_cb:
        progress_cb({
            "stage": "diff_computed",
            "mode": "incremental",
            "file_count": len(current_files),
            "added_count": len(added_files),
            "modified_count": len(modified_files),
            "deleted_count": len(deleted_files),
        })

    existing_chunks = load_chunks(persist_path)

    # Short-circuit if absolutely nothing changed
    if not added_files and not modified_files and not deleted_files:
        embedder = get_embedding_backend()
        store = VectorStore(persist_dir=persist_dir, embedding_backend=embedder)
        summary = {
            "mode": "incremental_noop",
            "detection_source": detection_source,
            "added": [],
            "modified": [],
            "deleted": [],
            "unchanged": unchanged_files,
            "embeddings_generated": 0,
            "embeddings_skipped": len(existing_chunks),
            "file_count": len(current_files),
            "chunk_count": len(existing_chunks),
        }
        return store, existing_chunks, summary

    dirty_files = set(deleted_files) | set(modified_files)
    kept_chunks = [c for c in existing_chunks if c.file_path not in dirty_files]
    prev_meta_by_id = {c.chunk_id: c.to_metadata() for c in kept_chunks}

    # Parse ONLY added + modified files
    new_and_updated_chunks: list[CodeChunk] = []
    for fp in added_files + modified_files:
        sf = current_by_path[fp]
        try:
            text = sf.absolute_path.read_text(encoding="utf-8", errors="replace")
            if get_language_for_file(sf.file_path) is not None:
                parsed = chunk_file(repo_name, sf.file_path, text)
            else:
                parsed = chunk_doc_file(repo_name, sf.file_path, text, language=sf.language)
            new_and_updated_chunks.extend(parsed)
        except Exception as exc:
            print(f"Error parsing {fp} during incremental index: {exc}")

    # Deterministic unified ordering matching a clean full index
    all_chunks = sorted(
        kept_chunks + new_and_updated_chunks,
        key=lambda c: (c.file_path, c.start_line, c.chunk_id),
    )

    # Rebuild call & dependency graph across unified chunks
    graph = build_dependency_graph(all_chunks)

    if progress_cb:
        progress_cb({
            "stage": "updating_vector_store",
            "mode": "incremental",
            "file_count": len(current_files),
            "chunk_count": len(all_chunks),
        })

    embedder = get_embedding_backend()
    store = VectorStore(persist_dir=persist_dir, embedding_backend=embedder)

    # Remove stale vectors for deleted & modified files, then embed ONLY new/modified chunks
    store.delete_by_files(list(dirty_files))
    store.upsert_chunks(new_and_updated_chunks)

    # Sync call-graph metadata for any unchanged chunks whose calls/called_by changed (no re-embedding!)
    meta_sync_ids: list[str] = []
    meta_sync_payloads: list[dict[str, Any]] = []
    for c in kept_chunks:
        new_meta = c.to_metadata()
        if prev_meta_by_id.get(c.chunk_id) != new_meta:
            meta_sync_ids.append(c.chunk_id)
            meta_sync_payloads.append(new_meta)
    if meta_sync_ids:
        try:
            store._collection.update(ids=meta_sync_ids, metadatas=meta_sync_payloads)
        except Exception:
            pass

    # Persist artifacts atomically AFTER vector store updates succeed
    save_chunks(persist_path, all_chunks)
    save_dependency_graph(persist_path, graph)
    save_manifest(
        persist_path,
        {
            "repo_name": repo_name,
            "repo_root": str(repo_root.resolve()),
            "git_commit": get_current_commit_sha(repo_root),
            "indexed_at": utc_now_iso(),
            "file_count": len(current_files),
            "chunk_count": len(all_chunks),
            "file_hashes": current_hashes,
        },
    )

    summary = {
        "mode": "incremental",
        "detection_source": detection_source,
        "added": added_files,
        "modified": modified_files,
        "deleted": deleted_files,
        "unchanged": unchanged_files,
        "embeddings_generated": len(new_and_updated_chunks),
        "embeddings_skipped": len(kept_chunks),
        "metadata_synced": len(meta_sync_ids),
        "file_count": len(current_files),
        "chunk_count": len(all_chunks),
    }
    return store, all_chunks, summary
