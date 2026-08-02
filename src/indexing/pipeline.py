"""
End-to-end indexing pipeline: repo -> source files -> structural chunks ->
call graph -> embeddings -> vector store.
"""

from __future__ import annotations

from pathlib import Path

from src.indexing.embeddings import get_embedding_backend
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import iter_source_files
from src.parsing.call_graph import build_call_graph
from src.parsing.chunker import CodeChunk, chunk_file


def build_index(repo_root: Path, repo_name: str, persist_dir: str) -> tuple[VectorStore, list[CodeChunk]]:
    source_files = iter_source_files(repo_root, repo_name)
    print(f"Found {len(source_files)} source files to index.")

    all_chunks: list[CodeChunk] = []
    for sf in source_files:
        try:
            text = sf.absolute_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"  skip {sf.file_path}: {e}")
            continue
        chunks = chunk_file(repo_name, sf.file_path, text)
        all_chunks.extend(chunks)

    print(f"Produced {len(all_chunks)} structural chunks.")

    build_call_graph(all_chunks)

    embedder = get_embedding_backend()
    store = VectorStore(persist_dir=persist_dir, embedding_backend=embedder)
    store.upsert_chunks(all_chunks)
    print(f"Indexed {store.count()} chunks into vector store at '{persist_dir}'.")

    return store, all_chunks
