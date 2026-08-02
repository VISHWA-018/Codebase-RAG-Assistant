# Codebase RAG Assistant

A Retrieval-Augmented Generation system that answers developer questions about a codebase — but instead of chunking files by character count like standard text RAG, it chunks **by AST structure** (functions, classes, methods) using Tree-sitter, so retrieved context is always a syntactically complete, meaningful unit of code.

> "Where is authentication handled?" → retrieves the actual `SessionManager.validate_session_token` method, with its class context, docstring, and call sites — not an arbitrary 500-character slice that cuts the function in half.

## Why this is different from a typical RAG tutorial

| Standard text RAG | This project |
|---|---|
| Fixed-size sliding-window chunks | Chunks = real AST nodes (function/class/method) |
| Character-count overlap | Structural hierarchy (`module.Class.method`) as metadata |
| Single similarity search | Hybrid: semantic search + BM25 symbol search + structural re-ranking |
| No code-aware context | Call-graph metadata (`calls` / `called_by`) built from static analysis |
| Generic prompt | Query classification routes to 4 different retrieval strategies |

## Architecture

```mermaid
flowchart TD
    A[GitHub Repository] -->|clone| B[Ingestion]
    B --> C[Tree-sitter Parser]
    C --> D[Structural Chunker]
    D --> E[Call-Graph Builder]
    E --> F[Embedding Backend]
    F --> G[(Chroma Vector DB)]
    E --> H[(BM25 Symbol Index)]

    I[Developer Query] --> J[Query Classifier]
    J --> K[Hybrid Retriever]
    G --> K
    H --> K
    K --> L[Context Expansion]
    L --> M[Claude Synthesis]
    M --> N[Answer with file:line citations]
```

**Pipeline:** Ingestion → Structural Chunking → Embedding → Retrieval → Synthesis

## How retrieval routing works

The retriever classifies each query before searching, so it doesn't run a full semantic search when a cheaper, more precise strategy exists:

| Query type | Example | Strategy |
|---|---|---|
| Symbol lookup | `explain validate_session_token` | Direct BM25/exact symbol match |
| Module explain | `explain the logic in auth/session.py` | Fetch all chunks for that file, ordered by line number |
| Dependency | `what calls validate_session_token` | Read the pre-built call-graph metadata directly — no embedding search |
| Conceptual | `where is authentication handled` | Hybrid semantic + BM25 search, merged and re-ranked by structural signals |

## Project structure

```
src/
├── ingestion/       # clone/read a repo, enumerate source files
├── parsing/
│   ├── language_registry.py   # per-language AST node config (add a language here)
│   ├── chunker.py             # walks the AST, emits structural chunks
│   └── call_graph.py          # lightweight static call-graph pass
├── indexing/
│   ├── embeddings.py          # pluggable local / OpenAI embedding backends
│   ├── vector_store.py        # ChromaDB wrapper with metadata filtering
│   └── pipeline.py            # wires ingestion -> chunking -> embedding -> storage
├── retrieval/
│   ├── query_classifier.py    # routes a query to the right retrieval strategy
│   ├── symbol_index.py        # BM25 keyword/symbol search
│   └── retriever.py           # hybrid search + structural re-ranking + context expansion
└── synthesis/
    └── llm.py                 # Claude-based answer generation with citation requirements
```

## Setup

```bash
git clone <this-repo>
cd codebase-rag-assistant
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY
```

## Usage

**Index a repository** (from GitHub or a local path):

```bash
python -m src.cli index --repo-url https://github.com/psf/requests --persist-dir ./chroma_db
# or
python -m src.cli index --repo-path ./some/local/repo --persist-dir ./chroma_db
```

**Ask a question:**

```bash
python -m src.cli ask "Where is authentication handled?" --persist-dir ./chroma_db
```

**Inspect retrieval without spending an LLM call** (useful while developing/tuning):

```bash
python -m src.cli ask "what calls validate_session_token" --persist-dir ./chroma_db --no-llm
```

## Web Interface & FastAPI Server

In addition to the CLI, a FastAPI backend and single-page web UI are included.

**Start the web application**:

```bash
uvicorn src.api:app --reload --port 8000
```

Open your browser at **`http://localhost:8000`** to access the web UI:
- **Repository Indexer Panel**: Trigger async background repository indexing with real-time file and chunk progress tracking.
- **Interactive Chat Feed**: Ask questions with instant retrieval strategy badges (`symbol`, `module`, `dependency`, `conceptual`).
- **Collapsible Code Citations**: View syntax-highlighted code chunks with `file_path:start_line-end_line` boundaries.

## Currently supported languages

Python, JavaScript, TypeScript, Go, Java — adding a new language is a matter of adding one entry to `src/parsing/language_registry.py` with the relevant Tree-sitter node types (no other code changes needed).

## Embedding backends

- **Local (default)** — `sentence-transformers`, runs on your machine, free, no API key.
- **OpenAI** — higher-quality embeddings via `text-embedding-3-small`, set `EMBEDDING_BACKEND=openai` in `.env`.

## Testing

```bash
pytest tests/
```

Includes unit tests verifying that chunk boundaries always align with AST node boundaries (never mid-function), that docstring extraction doesn't false-positive on plain code, and that the call graph correctly links callers to callees.

## Design notes / what to talk about in an interview

1. **Why AST-based chunking over sliding windows**: a fixed character window has no concept of "this is one function" — it can split a function signature from its body, or merge the tail of one method with the head of the next. Chunking at AST node boundaries guarantees every retrieved chunk is something an LLM (or a human) can read in isolation and understand.
2. **Why hybrid retrieval**: pure embedding similarity under-weights exact identifier matches (e.g., searching for `validate_session_token` might not rank the function named exactly that at #1). BM25 catches what embeddings miss; structural re-ranking then boosts results whose AST node type matches query intent (e.g. prefer classes for "explain the X system", functions for "how does X work").
3. **Why a call graph without an LLM call**: "what calls X" is a structural question, not a semantic one — answering it via a pre-built call-graph index is both faster and more accurate than hoping embedding similarity surfaces the right caller.
4. **Known limitation**: the call-graph pass is regex-based, not a true resolver — it can't disambiguate two same-named methods on different classes with full precision. A production version would add per-file import resolution to disambiguate identically-named symbols.

## Possible extensions

- Incremental re-indexing on git webhook (only re-parse changed files, keyed on commit SHA)
- A small evaluation harness: a fixed set of questions about a real open-source repo with expected file/function answers, to measure retrieval precision — this is the single strongest thing to add if you want a number to put on your resume (e.g. "improved retrieval precision from X% to Y% over naive chunking").
- A web UI with clickable `file:line` citations linking back to GitHub.
