"""
End-to-end clean indexing pipeline: repo -> source files -> structural chunks ->
dependency/call graph -> embeddings -> vector store + safe JSON metadata.
"""

from __future__ import annotations

from pathlib import Path

from src.indexing.embeddings import get_embedding_backend
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import get_current_commit_sha, iter_source_files
from src.parsing.call_graph import build_dependency_graph
from src.parsing.chunker import CodeChunk, chunk_file
from src.storage.index_store import (
    save_chunks,
    save_dependency_graph,
    save_manifest,
    utc_now_iso,
)


def build_index(
    repo_root: Path,
    repo_name: str,
    persist_dir: str,
    clean_reset: bool = True,
) -> tuple[VectorStore, list[CodeChunk]]:
    """Run a full repository indexing pass and persist chunks, graph, and manifest."""
    source_files = iter_source_files(repo_root, repo_name, with_hashes=True)
    print(f"Found {len(source_files)} source files to index.")

    all_chunks: list[CodeChunk] = []
    file_hashes: dict[str, str] = {}

    for sf in source_files:
        file_hashes[sf.file_path] = sf.sha256
        try:
            text = sf.absolute_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"  skip {sf.file_path}: {e}")
            continue
        chunks = chunk_file(repo_name, sf.file_path, text)
        all_chunks.extend(chunks)

    print(f"Produced {len(all_chunks)} structural chunks.")

    graph = build_dependency_graph(all_chunks)

    embedder = get_embedding_backend()
    store = VectorStore(persist_dir=persist_dir, embedding_backend=embedder)
    if clean_reset:
        store.reset_collection()
    store.upsert_chunks(all_chunks)
    print(f"Indexed {store.count()} chunks into vector store at '{persist_dir}'.")

    persist_path = Path(persist_dir)
    save_chunks(persist_path, all_chunks)
    save_dependency_graph(persist_path, graph)
    save_manifest(
        persist_path,
        {
            "repo_name": repo_name,
            "repo_root": str(repo_root.resolve()),
            "git_commit": get_current_commit_sha(repo_root),
            "indexed_at": utc_now_iso(),
            "file_count": len(source_files),
            "chunk_count": len(all_chunks),
            "file_hashes": file_hashes,
        },
    )

    return store, all_chunks
