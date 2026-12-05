"""
Safe JSON-based persistence for indexed chunks, file manifests, dependency graphs,
indexing job history, and RAG evaluation runs.

Replaces unsafe `pickle` serialization for primary storage while supporting
read-only migration from legacy `chunks.pkl` if present.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.parsing.chunker import CodeChunk

CHUNKS_JSON_NAME = "chunks.json"
LEGACY_CHUNKS_PKL_NAME = "chunks.pkl"
MANIFEST_JSON_NAME = "index_manifest.json"
GRAPH_JSON_NAME = "dependency_graph.json"
HISTORY_JSON_NAME = "indexing_history.json"
EVAL_RUNS_JSON_NAME = "eval_runs.json"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_chunks(persist_dir: Path, chunks: list[CodeChunk]) -> None:
    """Persist parsed CodeChunks safely as JSON."""
    data = [c.to_dict() for c in chunks]
    _atomic_write_json(persist_dir / CHUNKS_JSON_NAME, data)


def load_chunks(persist_dir: Path) -> list[CodeChunk]:
    """Load CodeChunks from JSON (falling back to legacy chunks.pkl if present)."""
    json_path = persist_dir / CHUNKS_JSON_NAME
    if json_path.exists():
        raw = _read_json(json_path, [])
        return [CodeChunk.from_dict(item) for item in raw]

    pkl_path = persist_dir / LEGACY_CHUNKS_PKL_NAME
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            loaded = pickle.load(f)
        # Migrate to JSON safely
        save_chunks(persist_dir, loaded)
        return loaded

    raise FileNotFoundError(f"No index found at '{persist_dir}'. Please index a repository first.")


def index_exists(persist_dir: Path) -> bool:
    return (persist_dir / CHUNKS_JSON_NAME).exists() or (persist_dir / LEGACY_CHUNKS_PKL_NAME).exists()


def save_manifest(persist_dir: Path, manifest: dict[str, Any]) -> None:
    _atomic_write_json(persist_dir / MANIFEST_JSON_NAME, manifest)


def load_manifest(persist_dir: Path) -> dict[str, Any]:
    return _read_json(persist_dir / MANIFEST_JSON_NAME, {})


def save_dependency_graph(persist_dir: Path, graph: dict[str, Any]) -> None:
    _atomic_write_json(persist_dir / GRAPH_JSON_NAME, graph)


def load_dependency_graph(persist_dir: Path) -> dict[str, Any]:
    return _read_json(persist_dir / GRAPH_JSON_NAME, {"nodes": [], "edges": [], "file_imports": {}, "stats": {}})


def append_indexing_history(persist_dir: Path, entry: dict[str, Any], max_entries: int = 100) -> None:
    history_path = persist_dir / HISTORY_JSON_NAME
    history: list[dict[str, Any]] = _read_json(history_path, [])
    # Update existing entry if same job_id exists
    updated = False
    for idx, item in enumerate(history):
        if item.get("job_id") == entry.get("job_id"):
            history[idx] = entry
            updated = True
            break
    if not updated:
        history.insert(0, entry)
    _atomic_write_json(history_path, history[:max_entries])


def load_indexing_history(persist_dir: Path) -> list[dict[str, Any]]:
    return _read_json(persist_dir / HISTORY_JSON_NAME, [])


def save_eval_run(persist_dir: Path, run_result: dict[str, Any], max_runs: int = 50) -> None:
    eval_path = persist_dir / EVAL_RUNS_JSON_NAME
    runs: list[dict[str, Any]] = _read_json(eval_path, [])
    runs.insert(0, run_result)
    _atomic_write_json(eval_path, runs[:max_runs])


def load_eval_runs(persist_dir: Path) -> list[dict[str, Any]]:
    return _read_json(persist_dir / EVAL_RUNS_JSON_NAME, [])
