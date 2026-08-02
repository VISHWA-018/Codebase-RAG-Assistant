"""
Command-line interface for the Codebase RAG Assistant.

Usage:
    python -m src.cli index --repo-url https://github.com/org/repo --persist-dir ./chroma_db
    python -m src.cli index --repo-path ./local/repo --persist-dir ./chroma_db
    python -m src.cli ask "Where is authentication handled?" --persist-dir ./chroma_db
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

from src.indexing.embeddings import get_embedding_backend
from src.indexing.pipeline import build_index
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import clone_repo
from src.retrieval.retriever import HybridRetriever
from src.retrieval.symbol_index import SymbolIndex
from src.synthesis.llm import synthesize_answer

CHUNKS_CACHE_NAME = "chunks.pkl"


def cmd_index(args: argparse.Namespace) -> None:
    if args.repo_url:
        repo_root = clone_repo(args.repo_url, Path("./_cloned_repos"))
        repo_name = repo_root.name
    elif args.repo_path:
        repo_root = Path(args.repo_path).resolve()
        repo_name = repo_root.name
    else:
        print("Provide either --repo-url or --repo-path", file=sys.stderr)
        sys.exit(1)

    persist_dir = Path(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    _store, chunks = build_index(repo_root, repo_name, str(persist_dir))

    # Cache the parsed chunks so `ask` can rebuild the BM25 symbol index
    # without re-parsing the whole repo every time.
    with open(persist_dir / CHUNKS_CACHE_NAME, "wb") as f:
        pickle.dump(chunks, f)


def cmd_ask(args: argparse.Namespace) -> None:
    persist_dir = Path(args.persist_dir)
    chunks_cache = persist_dir / CHUNKS_CACHE_NAME
    if not chunks_cache.exists():
        print(f"No index found at {persist_dir}. Run `index` first.", file=sys.stderr)
        sys.exit(1)

    with open(chunks_cache, "rb") as f:
        chunks = pickle.load(f)

    embedder = get_embedding_backend()
    store = VectorStore(persist_dir=str(persist_dir), embedding_backend=embedder)
    symbol_index = SymbolIndex(chunks)
    retriever = HybridRetriever(store, symbol_index)

    result = retriever.retrieve(args.question, top_k=args.top_k)

    print(f"\n[retrieval strategy: {result.query_type}] {result.note}")
    print(f"[{len(result.chunks)} chunks retrieved]\n")

    if args.no_llm:
        for c in result.chunks:
            m = c["metadata"]
            print(f"--- {m['file_path']}:{m['start_line']}-{m['end_line']}  ({m['symbol_path']}) ---")
            print(c["code"][:500])
            print()
        return

    answer = synthesize_answer(args.question, result.chunks, model=args.model)
    print(answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Codebase RAG Assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a repository")
    index_parser.add_argument("--repo-url", help="Git URL to clone")
    index_parser.add_argument("--repo-path", help="Local path to an existing repo")
    index_parser.add_argument("--persist-dir", default="./chroma_db", help="Where to persist the vector DB")
    index_parser.set_defaults(func=cmd_index)

    ask_parser = subparsers.add_parser("ask", help="Ask a question about an indexed repository")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--persist-dir", default="./chroma_db")
    ask_parser.add_argument("--top-k", type=int, default=6)
    ask_parser.add_argument("--model", default="claude-sonnet-4-6")
    ask_parser.add_argument("--no-llm", action="store_true", help="Skip LLM synthesis, just print retrieved chunks")
    ask_parser.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
