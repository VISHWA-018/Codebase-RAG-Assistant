"""
End-to-end clean indexing pipeline: repo -> source files -> structural chunks ->
dependency/call graph -> embeddings -> vector store + safe JSON metadata.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from src.indexing.embeddings import get_embedding_backend
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import get_current_commit_sha, iter_source_files
from src.parsing.call_graph import build_dependency_graph
from src.parsing.chunker import CodeChunk, chunk_doc_file, chunk_file
from src.parsing.language_registry import get_language_for_file
from src.storage.index_store import (
    save_chunks,
    save_dependency_graph,
    save_manifest,
    utc_now_iso,
)

ProgressCallback = Callable[[dict[str, Any]], None]


def _validate_pipeline_inputs(
    repo_root: Path | str,
    persist_dir: str | Path,
) -> tuple[Path, str]:
    """Validate `repo_root` and `persist_dir` before running indexing."""
    if repo_root is None or not isinstance(repo_root, (str, os.PathLike)):
        raise TypeError(
            f"repo_root must be a str or os.PathLike pointing to a directory, got {type(repo_root).__name__}"
        )
    if isinstance(repo_root, str) and not repo_root.strip():
        raise ValueError("repo_root must not be an empty string.")

    repo_path = Path(repo_root)
    if not repo_path.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")
    if not repo_path.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repo_path}")

    if persist_dir is None or not isinstance(persist_dir, (str, os.PathLike)):
        raise ValueError("persist_dir must be a non-empty directory path.")
    persist_str = str(persist_dir).strip()
    if not persist_str:
        raise ValueError("persist_dir must not be empty or whitespace-only.")

    return repo_path, persist_str


def build_index(
    repo_root: Path | str,
    repo_name: str,
    persist_dir: str,
    clean_reset: bool = True,
    progress_cb: ProgressCallback | None = None,
    source_type: str = "local",
) -> tuple[VectorStore, list[CodeChunk]]:
    """Run a full repository indexing pass and persist chunks, graph, and manifest."""
    repo_path, persist_str = _validate_pipeline_inputs(repo_root, persist_dir)

    if progress_cb:
        progress_cb({"stage": "discovering_files", "repo_name": repo_name})

    source_files = iter_source_files(repo_path, repo_name, with_hashes=True, include_docs=True)
    print(f"Found {len(source_files)} source files to index.")

    if progress_cb:
        progress_cb({
            "stage": "parsing_source_code",
            "repo_name": repo_name,
            "file_count": len(source_files),
            "files_discovered": len(source_files),
        })

    all_chunks: list[CodeChunk] = []
    file_hashes: dict[str, str] = {}
    files_indexed = 0

    for sf in source_files:
        file_hashes[sf.file_path] = sf.sha256
        try:
            text = sf.absolute_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"  skip {sf.file_path}: {e}")
            continue
        if get_language_for_file(sf.file_path) is not None:
            chunks = chunk_file(repo_name, sf.file_path, text)
        else:
            chunks = chunk_doc_file(repo_name, sf.file_path, text, language=sf.language)
        all_chunks.extend(chunks)
        if chunks:
            files_indexed += 1

    print(f"Produced {len(all_chunks)} structural chunks.")

    graph = build_dependency_graph(all_chunks)

    if progress_cb:
        progress_cb({
            "stage": "generating_embeddings",
            "repo_name": repo_name,
            "file_count": len(source_files),
            "files_discovered": len(source_files),
            "files_indexed": files_indexed,
            "chunk_count": len(all_chunks),
        })

    embedder = get_embedding_backend()
    store = VectorStore(persist_dir=persist_str, embedding_backend=embedder)
    if clean_reset:
        store.reset_collection()
    store.upsert_chunks(all_chunks)
    print(f"Indexed {store.count()} chunks into vector store at '{persist_str}'.")

    if progress_cb:
        progress_cb({
            "stage": "saving_index",
            "repo_name": repo_name,
            "file_count": len(source_files),
            "files_discovered": len(source_files),
            "files_indexed": files_indexed,
            "chunk_count": len(all_chunks),
        })

    persist_path = Path(persist_str)
    save_chunks(persist_path, all_chunks)
    save_dependency_graph(persist_path, graph)
    save_manifest(
        persist_path,
        {
            "repo_name": repo_name,
            "repo_root": str(repo_path.resolve()),
            "source_type": source_type,
            "git_commit": get_current_commit_sha(repo_path),
            "indexed_at": utc_now_iso(),
            "file_count": len(source_files),
            "files_indexed": files_indexed,
            "chunk_count": len(all_chunks),
            "file_hashes": file_hashes,
        },
    )

    return store, all_chunks
