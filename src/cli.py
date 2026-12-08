"""
Command-line interface for CodeMind AI (Codebase RAG Assistant).

Usage:
    python -m src.cli index --repo-url https://github.com/org/repo --persist-dir ./chroma_db
    python -m src.cli index --repo-path ./local/repo --persist-dir ./chroma_db
    python -m src.cli ask "Where is authentication handled?" --persist-dir ./chroma_db
    python -m src.cli ask "Where is authentication handled?" --provider gemini --persist-dir ./chroma_db
"""

from __future__ import annotations

import argparse
import sys

from src.config import (
    CLONED_REPOS_DIR,
    SUPPORTED_LLM_PROVIDERS,
    get_default_model_for_provider,
    resolve_llm_provider,
    validate_persist_dir,
    validate_repo_path,
)
from src.indexing.embeddings import get_embedding_backend
from src.indexing.pipeline import build_index
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import clone_repo
from src.retrieval.retriever import HybridRetriever
from src.retrieval.symbol_index import SymbolIndex
from src.storage.index_store import index_exists, load_chunks
from src.synthesis.llm import LLMProviderError, synthesize_answer


def cmd_index(args: argparse.Namespace) -> None:
    if args.repo_url:
        repo_root = clone_repo(args.repo_url, CLONED_REPOS_DIR)
        repo_name = repo_root.name
    elif args.repo_path:
        repo_root = validate_repo_path(args.repo_path)
        repo_name = repo_root.name
    else:
        print("Provide either --repo-url or --repo-path", file=sys.stderr)
        sys.exit(1)

    persist_dir = validate_persist_dir(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    build_index(repo_root, repo_name, str(persist_dir))


def cmd_ask(args: argparse.Namespace) -> None:
    persist_dir = validate_persist_dir(args.persist_dir)
    if not index_exists(persist_dir):
        print(f"No index found at {persist_dir}. Run `index` first.", file=sys.stderr)
        sys.exit(1)

    chunks = load_chunks(persist_dir)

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

    try:
        resolved_provider = resolve_llm_provider(args.provider)
        selected_model = args.model or get_default_model_for_provider(resolved_provider)
        answer = synthesize_answer(
            args.question,
            result.chunks,
            model=selected_model,
            provider=resolved_provider,
            no_llm=False,
        )
    except (LLMProviderError, ValueError) as exc:
        print(f"LLM synthesis error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeMind AI — Codebase RAG Assistant")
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
    ask_parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_LLM_PROVIDERS),
        default=None,
        help="LLM provider override (defaults to LLM_PROVIDER env or configured keys)",
    )
    ask_parser.add_argument(
        "--model",
        default=None,
        help="Model override (defaults to the active provider's configured model)",
    )
    ask_parser.add_argument("--no-llm", action="store_true", help="Skip LLM synthesis, just print retrieved chunks")
    ask_parser.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
