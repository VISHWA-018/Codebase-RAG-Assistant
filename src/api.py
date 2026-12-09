"""
FastAPI Backend for CodeMind AI (extended from Codebase RAG Assistant).

Provides validated REST endpoints for:
  - Repository Indexing (full & incremental) + Job Status + Indexing History
  - Repository Overview & File/Symbol Explorer
  - AI Code Assistant (/api/ask) & Code Explanation (/api/explain)
  - Interactive Dependency Graph (/api/graph, /api/graph/node/{id})
  - Change Impact Analyzer (/api/impact)
  - Duplicate Code Detector (/api/duplicates)
  - Test Case Recommendations (/api/tests/recommend)
  - RAG Evaluation Dashboard (/api/eval/dataset, /api/eval/run, /api/eval/history)
  - Architecture Generator (/api/architecture)
  - Runtime Settings (/api/settings)
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.analysis.architecture_generator import generate_architecture
from src.analysis.duplicate_detector import detect_duplicate_code
from src.analysis.graph_service import inspect_graph_node, query_dependency_graph
from src.analysis.impact_analyzer import analyze_change_impact
from src.analysis.test_recommender import recommend_tests
from src.config import (
    CLONED_REPOS_DIR,
    SUPPORTED_LLM_PROVIDERS,
    get_default_model_for_provider,
    get_runtime_settings,
    resolve_llm_provider,
    safe_resolve_subpath,
    validate_git_url,
    validate_persist_dir,
    validate_repo_path,
)
from src.evaluation.evaluator import generate_benchmark_dataset, run_evaluation_experiment
from src.indexing.embeddings import clear_embedding_cache, get_embedding_backend
from src.indexing.incremental import incremental_index
from src.indexing.pipeline import build_index
from src.indexing.vector_store import VectorStore
from src.ingestion.repo_loader import clone_repo
from src.ingestion.zip_loader import (
    ExtractedZipRepo,
    ZipUploadError,
    cleanup_temp_dir,
    extract_zip_safely,
    save_upload_to_temp_zip,
)
from src.parsing.call_graph import build_dependency_graph
from src.retrieval.retriever import HybridRetriever
from src.retrieval.symbol_index import SymbolIndex
from src.storage.index_store import (
    append_indexing_history,
    index_exists,
    load_chunks,
    load_dependency_graph,
    load_eval_runs,
    load_indexing_history,
    load_manifest,
    save_dependency_graph,
    utc_now_iso,
)
from src.synthesis.llm import (
    EmptyResponseError,
    InvalidAPIKeyError,
    LLMProviderError,
    MissingAPIKeyError,
    RateLimitError,
    explain_code_target,
    synthesize_answer,
)

app = FastAPI(
    title="CodeMind AI API",
    description="AI-Powered Software Repository Intelligence Platform",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# In-memory active job tracker
jobs: Dict[str, Dict[str, Any]] = {}
jobs_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class IndexRequest(BaseModel):
    repo_url: Optional[str] = None
    repo_path: Optional[str] = None
    persist_dir: str = "./chroma_db"
    incremental: bool = True


class IndexResponse(BaseModel):
    job_id: str
    repo_name: Optional[str] = None
    files_discovered: int = 0


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    file_count: int
    chunk_count: int
    stage: str = "queued"
    mode: str = "incremental"
    repo_name: Optional[str] = None
    files_discovered: int = 0
    files_indexed: int = 0
    diff_summary: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    persist_dir: str = "./chroma_db"
    top_k: int = Field(default=6, ge=1, le=25)
    no_llm: bool = False
    model: Optional[str] = None
    provider: Optional[str] = None
    strategy: str = "auto"


class AskResponse(BaseModel):
    answer: str
    retrieval_strategy: str
    note: str
    chunks: List[Dict[str, Any]]
    provider: Optional[str] = None
    model: Optional[str] = None


class ExplainRequest(BaseModel):
    target: str = Field(..., min_length=1)
    persist_dir: str = "./chroma_db"
    use_llm: bool = True
    model: Optional[str] = None
    provider: Optional[str] = None


class ImpactRequest(BaseModel):
    target: str = Field(..., min_length=1)
    persist_dir: str = "./chroma_db"
    max_depth: int = Field(default=4, ge=1, le=8)


class DuplicateRequest(BaseModel):
    persist_dir: str = "./chroma_db"
    min_lines: int = Field(default=4, ge=2, le=50)
    structural_threshold: float = Field(default=0.82, ge=0.5, le=1.0)
    semantic_threshold: float = Field(default=0.86, ge=0.5, le=1.0)
    include_semantic: bool = True


class TestRecommendRequest(BaseModel):
    persist_dir: str = "./chroma_db"
    target: Optional[str] = None
    use_llm: bool = False
    model: Optional[str] = None
    provider: Optional[str] = None


class EvalRunRequest(BaseModel):
    persist_dir: str = "./chroma_db"
    strategies: Optional[List[str]] = None
    top_k: int = Field(default=6, ge=1, le=20)
    evaluate_answers: bool = False
    custom_cases: Optional[List[Dict[str, Any]]] = None
    model: Optional[str] = None
    provider: Optional[str] = None


class ArchitectureRequest(BaseModel):
    persist_dir: str = "./chroma_db"
    use_llm: bool = False
    model: Optional[str] = None
    provider: Optional[str] = None


class SettingsUpdateRequest(BaseModel):
    embedding_backend: Optional[str] = None
    local_embedding_model: Optional[str] = None
    openai_embedding_model: Optional[str] = None
    llm_provider: Optional[str] = None
    gemini_model: Optional[str] = None
    default_llm_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require_index(persist_dir_str: str) -> Path:
    try:
        persist_dir = validate_persist_dir(persist_dir_str)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not index_exists(persist_dir):
        raise HTTPException(
            status_code=400,
            detail=f"No index found at '{persist_dir_str}'. Please index a repository first.",
        )
    return persist_dir


def _load_chunks_and_graph(persist_dir: Path):
    chunks = load_chunks(persist_dir)
    graph = load_dependency_graph(persist_dir)
    if not graph.get("nodes") and chunks:
        graph = build_dependency_graph(chunks)
        save_dependency_graph(persist_dir, graph)
    return chunks, graph


def _map_llm_error_to_http(exc: LLMProviderError) -> HTTPException:
    if isinstance(exc, MissingAPIKeyError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, InvalidAPIKeyError):
        return HTTPException(status_code=401, detail=str(exc))
    if isinstance(exc, RateLimitError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, EmptyResponseError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


# ---------------------------------------------------------------------------
# Indexing Endpoints
# ---------------------------------------------------------------------------
def run_indexing_job(
    job_id: str,
    repo_url: Optional[str],
    repo_path: Optional[str],
    persist_dir_str: str,
    incremental: bool = True,
) -> None:
    started_at = utc_now_iso()
    persist_dir = Path(persist_dir_str)
    target_label = repo_url or repo_path or "unknown"

    try:
        persist_dir = validate_persist_dir(persist_dir_str)
        persist_dir.mkdir(parents=True, exist_ok=True)

        if repo_url:
            repo_root = clone_repo(repo_url, CLONED_REPOS_DIR)
            repo_name = repo_root.name
        elif repo_path:
            repo_root = validate_repo_path(repo_path)
            repo_name = repo_root.name
        else:
            raise ValueError("Provide either repo_url or repo_path")

        def on_progress(info: Dict[str, Any]) -> None:
            with jobs_lock:
                if job_id in jobs:
                    jobs[job_id].update({
                        k: v for k, v in info.items()
                        if k in ("stage", "mode", "repo_name", "file_count", "files_discovered", "files_indexed", "chunk_count")
                    })

        if incremental:
            _store, all_chunks, diff_summary = incremental_index(
                repo_root, repo_name, str(persist_dir), progress_cb=on_progress
            )
        else:
            on_progress({"stage": "discovering_files", "mode": "full", "repo_name": repo_name})
            _store, all_chunks = build_index(
                repo_root,
                repo_name,
                str(persist_dir),
                clean_reset=True,
                progress_cb=on_progress,
                source_type="github" if repo_url else "local",
            )
            manifest = load_manifest(persist_dir)
            diff_summary = {
                "mode": "full",
                "detection_source": "clean_rebuild",
                "added": sorted(manifest.get("file_hashes", {}).keys()),
                "modified": [],
                "deleted": [],
                "unchanged": [],
                "embeddings_generated": len(all_chunks),
                "embeddings_skipped": 0,
                "file_count": manifest.get("file_count", 0),
                "files_indexed": manifest.get("files_indexed", manifest.get("file_count", 0)),
                "chunk_count": len(all_chunks),
            }

        finished_at = utc_now_iso()
        with jobs_lock:
            jobs[job_id].update({
                "status": "completed",
                "stage": "completed",
                "mode": diff_summary.get("mode", "incremental"),
                "repo_name": repo_name,
                "file_count": diff_summary.get("file_count", 0),
                "files_discovered": diff_summary.get("file_count", 0),
                "files_indexed": diff_summary.get("files_indexed", diff_summary.get("file_count", 0)),
                "chunk_count": len(all_chunks),
                "diff_summary": diff_summary,
            })

        append_indexing_history(
            persist_dir,
            {
                "job_id": job_id,
                "status": "completed",
                "target": target_label,
                "repo_name": repo_name,
                "mode": diff_summary.get("mode", "incremental"),
                "detection_source": diff_summary.get("detection_source", ""),
                "file_count": diff_summary.get("file_count", 0),
                "chunk_count": len(all_chunks),
                "added_count": len(diff_summary.get("added", [])),
                "modified_count": len(diff_summary.get("modified", [])),
                "deleted_count": len(diff_summary.get("deleted", [])),
                "embeddings_generated": diff_summary.get("embeddings_generated", 0),
                "embeddings_skipped": diff_summary.get("embeddings_skipped", 0),
                "started_at": started_at,
                "finished_at": finished_at,
                "error": None,
            },
        )

    except Exception as e:
        print(f"Indexing job {job_id} failed: {e}", file=sys.stderr)
        with jobs_lock:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["stage"] = "failed"
            jobs[job_id]["error"] = str(e)
        try:
            append_indexing_history(
                persist_dir,
                {
                    "job_id": job_id,
                    "status": "failed",
                    "target": target_label,
                    "mode": "incremental" if incremental else "full",
                    "started_at": started_at,
                    "finished_at": utc_now_iso(),
                    "error": str(e),
                },
            )
        except Exception:
            pass


def run_zip_indexing_job(
    job_id: str,
    extracted: ExtractedZipRepo,
    persist_dir_str: str,
) -> None:
    """Index an extracted ZIP repository via `build_index()` and clean up temp files safely."""
    started_at = utc_now_iso()
    persist_dir = Path(persist_dir_str)
    target_label = f"zip://{extracted.repo_name}"

    try:
        persist_dir = validate_persist_dir(persist_dir_str)
        persist_dir.mkdir(parents=True, exist_ok=True)

        def on_progress(info: Dict[str, Any]) -> None:
            with jobs_lock:
                if job_id in jobs:
                    jobs[job_id].update({
                        k: v for k, v in info.items()
                        if k in ("stage", "mode", "repo_name", "file_count", "files_discovered", "files_indexed", "chunk_count")
                    })

        _store, all_chunks = build_index(
            extracted.repo_root,
            extracted.repo_name,
            str(persist_dir),
            clean_reset=True,
            progress_cb=on_progress,
            source_type="zip",
        )
        manifest = load_manifest(persist_dir)
        diff_summary = {
            "mode": "zip",
            "detection_source": "zip_upload",
            "added": sorted(manifest.get("file_hashes", {}).keys()),
            "modified": [],
            "deleted": [],
            "unchanged": [],
            "embeddings_generated": len(all_chunks),
            "embeddings_skipped": 0,
            "file_count": manifest.get("file_count", 0),
            "files_indexed": manifest.get("files_indexed", manifest.get("file_count", 0)),
            "chunk_count": len(all_chunks),
        }

        finished_at = utc_now_iso()
        with jobs_lock:
            jobs[job_id].update({
                "status": "completed",
                "stage": "completed",
                "mode": "zip",
                "repo_name": extracted.repo_name,
                "file_count": diff_summary["file_count"],
                "files_discovered": diff_summary["file_count"],
                "files_indexed": diff_summary["files_indexed"],
                "chunk_count": len(all_chunks),
                "diff_summary": diff_summary,
            })

        append_indexing_history(
            persist_dir,
            {
                "job_id": job_id,
                "status": "completed",
                "target": target_label,
                "repo_name": extracted.repo_name,
                "mode": "zip",
                "detection_source": "zip_upload",
                "file_count": diff_summary["file_count"],
                "chunk_count": len(all_chunks),
                "added_count": len(diff_summary["added"]),
                "modified_count": 0,
                "deleted_count": 0,
                "embeddings_generated": len(all_chunks),
                "embeddings_skipped": 0,
                "started_at": started_at,
                "finished_at": finished_at,
                "error": None,
            },
        )
    except Exception as exc:
        print(f"ZIP indexing job {job_id} failed: {exc}", file=sys.stderr)
        with jobs_lock:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["stage"] = "failed"
            jobs[job_id]["error"] = str(exc)
        try:
            append_indexing_history(
                persist_dir,
                {
                    "job_id": job_id,
                    "status": "failed",
                    "target": target_label,
                    "repo_name": extracted.repo_name,
                    "mode": "zip",
                    "started_at": started_at,
                    "finished_at": utc_now_iso(),
                    "error": str(exc),
                },
            )
        except Exception:
            pass
    finally:
        cleanup_temp_dir(extracted.temp_dir)


@app.post("/api/index", response_model=IndexResponse)
def api_index(req: IndexRequest, background_tasks: BackgroundTasks):
    if not req.repo_url and not req.repo_path:
        raise HTTPException(status_code=400, detail="Must provide either repo_url or repo_path")

    try:
        validate_persist_dir(req.persist_dir)
        if req.repo_url:
            validate_git_url(req.repo_url)
        elif req.repo_path:
            validate_repo_path(req.repo_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "status": "running",
            "stage": "starting",
            "mode": "incremental" if req.incremental else "full",
            "repo_name": None,
            "file_count": 0,
            "files_discovered": 0,
            "files_indexed": 0,
            "chunk_count": 0,
            "diff_summary": None,
            "error": None,
        }

    background_tasks.add_task(
        run_indexing_job, job_id, req.repo_url, req.repo_path, req.persist_dir, req.incremental
    )
    return IndexResponse(job_id=job_id)


@app.post("/api/index/zip", response_model=IndexResponse)
def api_index_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    persist_dir: str = Form("./chroma_db"),
    repo_name: Optional[str] = Form(None),
):
    """Upload a local `.zip` repository archive, extract safely, and index via `build_index()`."""
    try:
        validate_persist_dir(persist_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    temp_dir: Optional[Path] = None
    try:
        temp_dir, zip_path = save_upload_to_temp_zip(file, file.filename)
        extracted = extract_zip_safely(
            zip_path,
            temp_dir,
            repo_name_hint=repo_name or file.filename,
        )
    except ZipUploadError as exc:
        cleanup_temp_dir(temp_dir)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        cleanup_temp_dir(temp_dir)
        raise HTTPException(status_code=400, detail=f"Failed to process ZIP archive: {exc}") from exc

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "status": "running",
            "stage": "extracting_files",
            "mode": "zip",
            "repo_name": extracted.repo_name,
            "file_count": extracted.files_discovered,
            "files_discovered": extracted.files_discovered,
            "files_indexed": 0,
            "chunk_count": 0,
            "diff_summary": None,
            "error": None,
        }

    background_tasks.add_task(run_zip_indexing_job, job_id, extracted, persist_dir)
    return IndexResponse(
        job_id=job_id,
        repo_name=extracted.repo_name,
        files_discovered=extracted.files_discovered,
    )


@app.get("/api/index/{job_id}/status", response_model=JobStatusResponse)
def api_index_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        file_count=job["file_count"],
        chunk_count=job["chunk_count"],
        stage=job.get("stage", "running"),
        mode=job.get("mode", "incremental"),
        repo_name=job.get("repo_name"),
        files_discovered=job.get("files_discovered", job.get("file_count", 0)),
        files_indexed=job.get("files_indexed", 0),
        diff_summary=job.get("diff_summary"),
        error=job["error"],
    )


@app.get("/api/indexing/history")
def api_indexing_history(persist_dir: str = Query("./chroma_db")):
    try:
        pdir = validate_persist_dir(persist_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"history": load_indexing_history(pdir), "manifest": load_manifest(pdir)}


# ---------------------------------------------------------------------------
# Overview & Explorer Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/overview")
def api_overview(persist_dir: str = Query("./chroma_db")):
    pdir = _require_index(persist_dir)
    chunks, graph = _load_chunks_and_graph(pdir)
    manifest = load_manifest(pdir)

    non_preamble = [c for c in chunks if c.node_type != "module_preamble"]
    lang_counts = Counter(c.language for c in chunks if c.node_type != "module_preamble")
    file_langs = {}
    for c in chunks:
        file_langs[c.file_path] = c.language

    node_types = Counter(
        "class" if "class" in c.node_type or "interface" in c.node_type
        else ("method" if c.parent_class else "function")
        for c in non_preamble
    )

    top_complex = sorted(non_preamble, key=lambda c: c.complexity, reverse=True)[:8]
    top_connected = sorted(
        non_preamble,
        key=lambda c: len(c.calls) + len(c.called_by),
        reverse=True,
    )[:8]

    return {
        "repo_name": manifest.get("repo_name", chunks[0].repo if chunks else "Repository"),
        "repo_root": manifest.get("repo_root", ""),
        "git_commit": manifest.get("git_commit", "unknown"),
        "indexed_at": manifest.get("indexed_at", ""),
        "file_count": len(file_langs),
        "chunk_count": len(chunks),
        "symbol_count": len(non_preamble),
        "languages": dict(Counter(file_langs.values())),
        "symbol_languages": dict(lang_counts),
        "node_types": dict(node_types),
        "graph_stats": graph.get("stats", {}),
        "top_complex": [
            {
                "symbol_path": c.symbol_path,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "complexity": c.complexity,
            }
            for c in top_complex
        ],
        "top_connected": [
            {
                "symbol_path": c.symbol_path,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "calls_count": len(c.calls),
                "called_by_count": len(c.called_by),
            }
            for c in top_connected
        ],
    }


@app.get("/api/explorer/tree")
def api_explorer_tree(persist_dir: str = Query("./chroma_db")):
    pdir = _require_index(persist_dir)
    chunks, _ = _load_chunks_and_graph(pdir)

    files_map: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        entry = files_map.setdefault(
            c.file_path,
            {
                "file_path": c.file_path,
                "language": c.language,
                "symbols": [],
            },
        )
        if c.node_type != "module_preamble":
            entry["symbols"].append({
                "chunk_id": c.chunk_id,
                "symbol_name": c.symbol_name,
                "symbol_path": c.symbol_path,
                "node_type": c.node_type,
                "parent_class": c.parent_class,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "complexity": c.complexity,
                "calls": c.calls,
                "called_by": c.called_by,
            })

    files = sorted(files_map.values(), key=lambda f: f["file_path"])
    for f in files:
        f["symbols"].sort(key=lambda s: s["start_line"])

    all_symbols = sorted(
        [
            {
                "chunk_id": c.chunk_id,
                "symbol_path": c.symbol_path,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "node_type": c.node_type,
            }
            for c in chunks
            if c.node_type != "module_preamble"
        ],
        key=lambda s: (s["file_path"], s["start_line"]),
    )
    return {"files": files, "symbols": all_symbols}


@app.get("/api/explorer/file")
def api_explorer_file(
    persist_dir: str = Query("./chroma_db"),
    file_path: str = Query(...),
):
    pdir = _require_index(persist_dir)
    chunks, _ = _load_chunks_and_graph(pdir)
    manifest = load_manifest(pdir)
    norm_fp = file_path.strip().replace("\\", "/")

    file_chunks = sorted((c for c in chunks if c.file_path == norm_fp), key=lambda c: c.start_line)
    if not file_chunks:
        raise HTTPException(status_code=404, detail=f"File '{norm_fp}' not found in index")

    content: Optional[str] = None
    repo_root_str = manifest.get("repo_root", "")
    if repo_root_str and Path(repo_root_str).exists():
        try:
            target = safe_resolve_subpath(Path(repo_root_str), norm_fp)
            if target.is_file():
                content = target.read_text(encoding="utf-8", errors="replace")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if content is None:
        content = "\n\n".join(c.code for c in file_chunks)

    return {
        "file_path": norm_fp,
        "language": file_chunks[0].language,
        "content": content,
        "symbols": [c.to_dict() for c in file_chunks if c.node_type != "module_preamble"],
    }


# ---------------------------------------------------------------------------
# AI Code Assistant & Code Explanation
# ---------------------------------------------------------------------------
@app.post("/api/ask", response_model=AskResponse)
def api_ask(req: AskRequest):
    pdir = _require_index(req.persist_dir)
    try:
        resolved_provider = "retrieval_only" if req.no_llm else resolve_llm_provider(req.provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        chunks = load_chunks(pdir)
        embedder = get_embedding_backend()
        store = VectorStore(persist_dir=str(pdir), embedding_backend=embedder)
        symbol_index = SymbolIndex(chunks)
        retriever = HybridRetriever(store, symbol_index)

        result = retriever.retrieve(req.question, top_k=req.top_k, strategy=req.strategy)

        if req.no_llm or resolved_provider == "retrieval_only":
            notice = ""
            if not req.no_llm and resolved_provider == "retrieval_only":
                notice = "\n\n*(Note: Retrieval-only mode active; raw retrieved AST chunks are returned below.)*"

            chunk_summaries = []
            for idx, c in enumerate(result.chunks, 1):
                m = c["metadata"]
                chunk_summaries.append(
                    f"**Chunk #{idx}**: `{m['file_path']}:{m['start_line']}-{m['end_line']}` (`{m.get('symbol_path', '')}`)\n"
                    f"```\n{c['code'][:300]}{'...' if len(c['code']) > 300 else ''}\n```"
                )

            answer = (
                f"Retrieved **{len(result.chunks)}** chunks using the **{result.query_type}** strategy ({result.note})."
                f"{notice}\n\n" + "\n\n".join(chunk_summaries)
            )
            used_model = "retrieval_only"
        else:
            used_model = (req.model or "").strip() or get_default_model_for_provider(resolved_provider)
            answer = synthesize_answer(
                req.question,
                result.chunks,
                model=used_model,
                provider=resolved_provider,
                no_llm=False,
            )

        return AskResponse(
            answer=answer,
            retrieval_strategy=result.query_type,
            note=result.note,
            chunks=result.chunks,
            provider=resolved_provider,
            model=used_model,
        )
    except HTTPException:
        raise
    except LLMProviderError as exc:
        raise _map_llm_error_to_http(exc) from exc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error executing query: {str(e)}")


@app.post("/api/explain")
def api_explain(req: ExplainRequest):
    pdir = _require_index(req.persist_dir)
    try:
        resolved_provider = "retrieval_only" if not req.use_llm else resolve_llm_provider(req.provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunks, _ = _load_chunks_and_graph(pdir)
    norm_t = req.target.strip().replace("\\", "/")

    matched = [
        c for c in chunks
        if c.symbol_path == norm_t or c.file_path == norm_t or c.chunk_id == norm_t or c.symbol_name == norm_t
    ]
    if not matched:
        raise HTTPException(status_code=404, detail=f"Target '{req.target}' not found in index")

    formatted = [
        {"id": c.chunk_id, "code": c.code, "metadata": c.to_metadata()}
        for c in matched[:8]
    ]

    if not req.use_llm or resolved_provider == "retrieval_only":
        lines = [f"### Static Code Explanation: `{req.target}`"]
        if req.use_llm and resolved_provider == "retrieval_only":
            lines.append("*(Static AST breakdown shown because retrieval-only mode is active.)*")
        for c in matched[:6]:
            lines.append(
                f"- **`{c.symbol_path}`** (`{c.file_path}:{c.start_line}-{c.end_line}`, complexity={c.complexity})\n"
                f"  - Signature: `{c.signature}`\n"
                f"  - Docstring: {c.docstring or 'None'}\n"
                f"  - Calls: {', '.join(c.calls) or 'None'} | Called by: {', '.join(c.called_by) or 'None'}"
            )
        explanation = "\n".join(lines)
        source = "static_ast"
        used_model = "retrieval_only"
    else:
        used_model = (req.model or "").strip() or get_default_model_for_provider(resolved_provider)
        try:
            explanation = explain_code_target(
                req.target,
                formatted,
                model=used_model,
                provider=resolved_provider,
            )
        except LLMProviderError as exc:
            raise _map_llm_error_to_http(exc) from exc
        source = resolved_provider

    return {
        "target": req.target,
        "source": source,
        "provider": resolved_provider,
        "model": used_model,
        "explanation": explanation,
        "chunks": formatted,
    }


# ---------------------------------------------------------------------------
# Dependency Graph Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/graph")
def api_graph(
    persist_dir: str = Query("./chroma_db"),
    search: str = Query(""),
    kinds: str = Query(""),
    edge_types: str = Query("calls,imports,inherits"),
    focus_node: str = Query(""),
    depth: int = Query(2, ge=1, le=5),
    max_nodes: int = Query(250, ge=10, le=1000),
):
    pdir = _require_index(persist_dir)
    chunks, graph = _load_chunks_and_graph(pdir)
    kind_list = [k.strip() for k in kinds.split(",") if k.strip()] if kinds else None
    edge_list = [e.strip() for e in edge_types.split(",") if e.strip()] if edge_types else None

    return query_dependency_graph(
        graph=graph,
        chunks=chunks,
        search=search,
        kinds=kind_list,
        edge_types=edge_list,
        focus_node_id=focus_node.strip() or None,
        depth=depth,
        max_nodes=max_nodes,
    )


@app.get("/api/graph/node/{node_id:path}")
def api_graph_node(node_id: str, persist_dir: str = Query("./chroma_db")):
    pdir = _require_index(persist_dir)
    chunks, graph = _load_chunks_and_graph(pdir)
    try:
        return inspect_graph_node(node_id, chunks, graph)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Change Impact Analyzer
# ---------------------------------------------------------------------------
@app.post("/api/impact")
def api_impact(req: ImpactRequest):
    pdir = _require_index(req.persist_dir)
    chunks, graph = _load_chunks_and_graph(pdir)
    try:
        return analyze_change_impact(chunks, graph, req.target, max_depth=req.max_depth)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Duplicate Code Detector
# ---------------------------------------------------------------------------
@app.post("/api/duplicates")
def api_duplicates(req: DuplicateRequest):
    pdir = _require_index(req.persist_dir)
    chunks, _ = _load_chunks_and_graph(pdir)
    embeddings_by_id: Dict[str, List[float]] = {}
    if req.include_semantic:
        try:
            embedder = get_embedding_backend()
            store = VectorStore(persist_dir=str(pdir), embedding_backend=embedder)
            embeddings_by_id = store.get_all_embeddings()
        except Exception:
            embeddings_by_id = {}

    return detect_duplicate_code(
        chunks=chunks,
        embeddings_by_id=embeddings_by_id,
        min_lines=req.min_lines,
        structural_threshold=req.structural_threshold,
        semantic_threshold=req.semantic_threshold,
    )


# ---------------------------------------------------------------------------
# Test Case Recommendation
# ---------------------------------------------------------------------------
@app.post("/api/tests/recommend")
def api_test_recommend(req: TestRecommendRequest):
    pdir = _require_index(req.persist_dir)
    chunks, graph = _load_chunks_and_graph(pdir)
    try:
        return recommend_tests(
            chunks=chunks,
            graph=graph,
            target=req.target,
            use_llm=req.use_llm,
            model=req.model,
            provider=req.provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# RAG Evaluation Dashboard
# ---------------------------------------------------------------------------
@app.get("/api/eval/dataset")
def api_eval_dataset(persist_dir: str = Query("./chroma_db"), max_cases: int = Query(12, ge=1, le=50)):
    pdir = _require_index(persist_dir)
    chunks, _ = _load_chunks_and_graph(pdir)
    return {"dataset": generate_benchmark_dataset(chunks, max_cases=max_cases)}


@app.post("/api/eval/run")
def api_eval_run(req: EvalRunRequest):
    pdir = _require_index(req.persist_dir)
    chunks, _ = _load_chunks_and_graph(pdir)
    embedder = get_embedding_backend()
    store = VectorStore(persist_dir=str(pdir), embedding_backend=embedder)
    try:
        return run_evaluation_experiment(
            vector_store=store,
            chunks=chunks,
            persist_dir=pdir,
            dataset=req.custom_cases,
            strategies=req.strategies,
            top_k=req.top_k,
            evaluate_answers=req.evaluate_answers,
            model=req.model,
            provider=req.provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/eval/history")
def api_eval_history(persist_dir: str = Query("./chroma_db")):
    try:
        pdir = validate_persist_dir(persist_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"runs": load_eval_runs(pdir)}


# ---------------------------------------------------------------------------
# Automatic Architecture Generator
# ---------------------------------------------------------------------------
@app.post("/api/architecture")
def api_architecture(req: ArchitectureRequest):
    pdir = _require_index(req.persist_dir)
    chunks, graph = _load_chunks_and_graph(pdir)
    manifest = load_manifest(pdir)
    repo_name = manifest.get("repo_name", chunks[0].repo if chunks else "Repository")
    return generate_architecture(
        chunks=chunks,
        graph=graph,
        repo_name=repo_name,
        use_llm=req.use_llm,
        model=req.model,
        provider=req.provider,
    )


# ---------------------------------------------------------------------------
# Settings Endpoints (keys masked, never exposed raw)
# ---------------------------------------------------------------------------
@app.get("/api/settings")
def api_get_settings():
    return get_runtime_settings()


@app.post("/api/settings")
def api_update_settings(req: SettingsUpdateRequest):
    if req.embedding_backend:
        if req.embedding_backend.lower() not in ("local", "openai"):
            raise HTTPException(status_code=400, detail="embedding_backend must be 'local' or 'openai'")
        os.environ["EMBEDDING_BACKEND"] = req.embedding_backend.lower()
        clear_embedding_cache()
    if req.local_embedding_model:
        os.environ["LOCAL_EMBEDDING_MODEL"] = req.local_embedding_model.strip()
        clear_embedding_cache()
    if req.openai_embedding_model:
        os.environ["OPENAI_EMBEDDING_MODEL"] = req.openai_embedding_model.strip()
        clear_embedding_cache()
    if req.llm_provider is not None:
        cleaned_provider = req.llm_provider.strip().lower()
        if not cleaned_provider:
            os.environ.pop("LLM_PROVIDER", None)
        else:
            if cleaned_provider not in SUPPORTED_LLM_PROVIDERS:
                raise HTTPException(
                    status_code=400,
                    detail=f"llm_provider must be one of {', '.join(SUPPORTED_LLM_PROVIDERS)}",
                )
            os.environ["LLM_PROVIDER"] = cleaned_provider
    if req.gemini_model:
        os.environ["GEMINI_MODEL"] = req.gemini_model.strip()
    if req.default_llm_model:
        os.environ["DEFAULT_LLM_MODEL"] = req.default_llm_model.strip()
    if req.gemini_api_key is not None and req.gemini_api_key.strip():
        os.environ["GEMINI_API_KEY"] = req.gemini_api_key.strip()
    if req.anthropic_api_key is not None and req.anthropic_api_key.strip():
        os.environ["ANTHROPIC_API_KEY"] = req.anthropic_api_key.strip()
    if req.openai_api_key is not None and req.openai_api_key.strip():
        os.environ["OPENAI_API_KEY"] = req.openai_api_key.strip()
    return get_runtime_settings()


# ---------------------------------------------------------------------------
# Serve Static Frontend
# ---------------------------------------------------------------------------
static_dir = Path("./static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def read_root():
    index_file = Path("./static/index.html")
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "CodeMind AI API is running. Place static/index.html to view web UI."}
