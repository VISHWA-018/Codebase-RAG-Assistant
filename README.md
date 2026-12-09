# CodeMind AI
### AI-Powered Software Repository Intelligence Platform

> Extended from **Codebase-RAG-Assistant** — preserving its Tree-sitter AST chunking, ChromaDB + BM25 hybrid retrieval, and Claude synthesis architecture while transforming it into a full developer intelligence platform.

---

## Core Capabilities

| Capability | Description | Module |
|---|---|---|
| **AST Structural Chunking** | Tree-sitter parsing for Python, JavaScript, TypeScript, Go, and Java — extracts classes, methods, functions, docstrings, imports, parameters, and cyclomatic complexity | `src/parsing/chunker.py` |
| **AST Call & Dependency Graph** | Static AST call-site + import resolution (`self.method()`, `var = Class(); var.method()`, module aliases), distinguishing verified dependencies from ambiguous matches | `src/parsing/call_graph.py` |
| **Hybrid RAG Assistant** | Query-routed retrieval (`symbol`, `module`, `dependency`, `conceptual`) combining ChromaDB cosine similarity, BM25 lexical search, structural re-ranking, and Claude synthesis | `src/retrieval/`, `src/synthesis/` |
| **Change Impact Analyzer** | Traces Direct callers/importers, multi-hop Indirect dependents, and heuristic Potential risks with exact `file:line` citations and exportable Markdown reports | `src/analysis/impact_analyzer.py` |
| **Interactive Dependency Graph** | Cytoscape.js visualization with search, edge-type filters, neighborhood focus highlighting, and click-to-inspect source viewer | `src/analysis/graph_service.py` |
| **Duplicate Code Detector** | 3-tier clone detection: Exact AST hash, Structural AST similarity (Type-2/3 clones), and Semantic embedding similarity | `src/analysis/duplicate_detector.py` |
| **AI Test Recommendations** | Maps existing test files to targets, identifies uncovered branches/exceptions, and generates `pytest` templates (explicitly marked as unexecuted) | `src/analysis/test_recommender.py` |
| **RAG Evaluation Dashboard** | Measures real **Precision@K**, **Recall@K**, **MRR**, **Latency**, **Citation Accuracy**, and optional **Answer Faithfulness** across retrieval strategies | `src/evaluation/evaluator.py` |
| **Incremental Indexing** | Detects added, modified, and deleted files via Git diff + SHA-256 hashes; prunes stale Chroma vectors and skips unchanged embeddings | `src/indexing/incremental.py` |
| **Architecture Generator** | Generates Mermaid `flowchart`, `classDiagram`, and `sequenceDiagram` diagrams, execution flow narratives, and exportable Markdown docs | `src/analysis/architecture_generator.py` |

---

## Architecture

```mermaid
flowchart TD
    A[Local Repo / Git URL] -->|Git + SHA-256| B[Incremental Ingestion]
    B --> C[Tree-sitter AST Chunker]
    C --> D[AST Call & Import Graph]
    D --> E[Embedding Backend]
    E --> F[(ChromaDB Vector Store)]
    D --> G[(Safe JSON Store + BM25)]

    F --> H[Hybrid Retriever]
    G --> H
    H --> I[Claude Synthesis]

    G --> J[Impact Analyzer]
    G --> K[Duplicate Detector]
    G --> L[Test Recommender]
    G --> M[Architecture Generator]
    H --> N[RAG Evaluator]

    I --> O[CodeMind AI Web Dashboard & FastAPI]
    J --> O
    K --> O
    L --> O
    M --> O
    N --> O
```

---

## Project Structure

```text
src/
├── config.py                      # .env loading, cached embedder config, path/URL security
├── api.py                         # FastAPI backend & validated REST endpoints
├── cli.py                         # CLI (`index` & `ask`)
├── ingestion/
│   └── repo_loader.py             # Safe git clone, file enumeration, SHA-256 & git diff
├── parsing/
│   ├── language_registry.py       # Per-language Tree-sitter node configs
│   ├── chunker.py                 # AST structural chunker + metadata extraction
│   └── call_graph.py              # AST call-site & import-resolved dependency graph
├── indexing/
│   ├── embeddings.py              # Thread-safe cached local / OpenAI embedding backends
│   ├── vector_store.py            # ChromaDB wrapper with file-level deletion & reset
│   ├── pipeline.py                # Clean full repository index pipeline
│   └── incremental.py             # Incremental Git + SHA-256 indexing pipeline
├── retrieval/
│   ├── query_classifier.py        # Query intent router
│   ├── symbol_index.py            # BM25 lexical & exact symbol lookup
│   └── retriever.py               # Hybrid retrieval, structural re-ranking & expansion
├── analysis/
│   ├── impact_analyzer.py         # Direct / Indirect / Potential change impact engine
│   ├── graph_service.py           # Subgraph filtering & node inspection
│   ├── duplicate_detector.py      # Exact, structural AST, and semantic clone detection
│   ├── test_recommender.py        # Test mapping, gap detection & pytest template generator
│   └── architecture_generator.py  # Mermaid diagrams & architecture doc generator
├── evaluation/
│   └── evaluator.py               # Precision@K, Recall@K, MRR, latency & citation evaluator
├── storage/
│   └── index_store.py             # Atomic JSON persistence (chunks, graph, manifest, history, evals)
└── synthesis/
    └── llm.py                     # Anthropic Claude grounded synthesis & code explanation
static/
├── index.html                     # Dark developer dashboard shell
└── app.js                         # React 18 12-view CodeMind AI interface
tests/
├── test_chunker.py
├── test_parsing_and_security.py
├── test_priority2_analysis.py
├── test_priority3_recommender_arch.py
├── test_priority4_eval_incremental.py
└── test_api_integration.py
```

---

## Setup & Running

1. **Install dependencies**

```bash
pip install -r requirements.txt
cp .env.example .env
# Optionally add ANTHROPIC_API_KEY in .env for Claude synthesis & LLM evaluation
```

2. **Start the CodeMind AI Web Platform**

```bash
uvicorn src.api:app --reload --port 8000
```

Open **`http://localhost:8000`** in your browser. All 12 dashboard sections are available in the left navigation:
- Repository Overview
- Repository Explorer
- AI Code Assistant
- Code Explanation
- Dependency Graph
- Change Impact Analyzer
- Duplicate Code Detector
- Test Recommendations
- RAG Evaluation
- Architecture Generator
- Indexing & History
- Settings

3. **CLI Usage (Backward-Compatible)**

```bash
python -m src.cli index --repo-path ./examples/sample_repo --persist-dir ./chroma_db
python -m src.cli ask "what calls validate_session_token" --persist-dir ./chroma_db --no-llm
```

---

## Indexing Modes & Render Cloud Compatibility

In **Indexing & History**, CodeMind AI supports three repository sources:
- **Local Path**: Index a directory on the server filesystem (`POST /api/index`).
- **GitHub URL**: Shallow-clone and index a public Git repository (`POST /api/index`).
- **Upload ZIP**: Upload a local `.zip` archive from the browser via `POST /api/index/zip` (`multipart/form-data`), stream-validate size/extension/entries (blocking ZIP Slip, path traversal, symlinks, and ZIP bombs), extract to an isolated temporary directory, run `build_index()`, and clean up temporary extracted files automatically.

> **Render Ephemeral Filesystem Notice**: On Render free/ephemeral instances, temporary upload files, `chroma_db/` vectors, and JSON index artifacts do **not** persist across service restarts or redeployments unless a persistent disk is mounted at `persist_dir`.

## Testing

```bash
pytest tests/ -v
```

Covers AST chunking across languages, AST call-graph & import resolution, path traversal and Git URL security validation, Change Impact Analysis, Dependency Graph inspection, Duplicate Detection, Test Recommendation, Architecture Generation, Incremental Indexing consistency, RAG Evaluation metrics, and full FastAPI + static frontend integration.
