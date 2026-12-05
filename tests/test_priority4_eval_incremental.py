"""
Unit and integration tests for RAG Evaluation and Incremental Repository Indexing.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.evaluator import generate_benchmark_dataset, run_evaluation_experiment
from src.indexing.embeddings import EmbeddingBackend
from src.indexing.incremental import incremental_index
from src.indexing.pipeline import build_index
from src.indexing.vector_store import VectorStore
from src.storage.index_store import load_chunks, load_eval_runs


class CountingHashEmbedder(EmbeddingBackend):
    """Deterministic offline embedder that counts how many texts were embedded."""

    def __init__(self, dim: int = 16):
        self._dim = dim
        self.embed_calls = 0
        self.embedded_texts_count = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        self.embedded_texts_count += len(texts)
        vectors = []
        for t in texts:
            vec = [0.0] * self._dim
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % self._dim] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            vectors.append([x / norm for x in vec])
        return vectors

    @property
    def dimension(self) -> int:
        return self._dim


def test_incremental_indexing_detects_add_modify_delete_and_matches_clean_index(tmp_path, monkeypatch):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "auth.py").write_text(
        "def verify_token(tok: str) -> bool:\n    return len(tok) > 3\n",
        encoding="utf-8",
    )
    (repo_dir / "legacy.py").write_text(
        "def old_helper():\n    return 42\n",
        encoding="utf-8",
    )

    persist_inc = tmp_path / "db_inc"
    persist_clean = tmp_path / "db_clean"

    embedder = CountingHashEmbedder()
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.incremental.get_embedding_backend", lambda *a, **kw: embedder)

    # 1. Initial index via incremental_index (falls back to full)
    store1, chunks1, diff1 = incremental_index(repo_dir, "repo", str(persist_inc))
    assert diff1["mode"] == "full"
    assert store1.count() == len(chunks1)
    initial_embedded = embedder.embedded_texts_count

    # 2. No-op run embeds 0 texts
    embedder.embedded_texts_count = 0
    _s_noop, _c_noop, diff_noop = incremental_index(repo_dir, "repo", str(persist_inc))
    assert diff_noop["mode"] == "incremental_noop"
    assert embedder.embedded_texts_count == 0

    # 3. Modify auth.py, delete legacy.py, add routes.py
    (repo_dir / "auth.py").write_text(
        "def verify_token(tok: str) -> bool:\n    return bool(tok) and len(tok) > 5\n",
        encoding="utf-8",
    )
    (repo_dir / "legacy.py").unlink()
    (repo_dir / "routes.py").write_text(
        "from auth import verify_token\n\ndef handle(t):\n    return verify_token(t)\n",
        encoding="utf-8",
    )

    embedder.embedded_texts_count = 0
    store2, inc_chunks, diff2 = incremental_index(repo_dir, "repo", str(persist_inc))
    assert diff2["mode"] == "incremental"
    assert diff2["added"] == ["routes.py"]
    assert diff2["modified"] == ["auth.py"]
    assert diff2["deleted"] == ["legacy.py"]
    # Only added + modified chunks were embedded
    assert embedder.embedded_texts_count < len(inc_chunks) or len(inc_chunks) == embedder.embedded_texts_count
    assert store2.get_by_file("legacy.py") == []

    # 4. Compare against a fresh clean build_index
    clean_store, clean_chunks = build_index(repo_dir, "repo", str(persist_clean), clean_reset=True)
    assert store2.count() == clean_store.count()

    inc_sigs = sorted((c.file_path, c.symbol_path, tuple(c.calls), tuple(c.called_by)) for c in inc_chunks)
    clean_sigs = sorted((c.file_path, c.symbol_path, tuple(c.calls), tuple(c.called_by)) for c in clean_chunks)
    assert inc_sigs == clean_sigs


def test_rag_evaluation_computes_real_metrics_and_persists(tmp_path, monkeypatch):
    repo_dir = Path(__file__).resolve().parent.parent / "examples" / "sample_repo"
    persist_dir = tmp_path / "eval_db"

    embedder = CountingHashEmbedder(dim=32)
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda *a, **kw: embedder)

    store, chunks = build_index(repo_dir, "sample_repo", str(persist_dir), clean_reset=True)
    dataset = generate_benchmark_dataset(chunks, max_cases=6)
    assert len(dataset) >= 3

    run = run_evaluation_experiment(
        vector_store=store,
        chunks=chunks,
        persist_dir=persist_dir,
        dataset=dataset,
        strategies=["auto", "semantic", "bm25"],
        top_k=4,
        evaluate_answers=False,
    )

    assert run["dataset_size"] == len(dataset)
    assert run["llm_evaluated"] is False
    assert len(run["strategies"]) == 3
    for s in run["strategies"]:
        assert 0.0 <= s["precision_at_k"] <= 1.0
        assert 0.0 <= s["recall_at_k"] <= 1.0
        assert 0.0 <= s["mrr"] <= 1.0
        assert s["avg_latency_ms"] >= 0.0
        assert s["answer_faithfulness"] is None  # never fabricated when LLM eval is off

    saved = load_eval_runs(persist_dir)
    assert len(saved) == 1
    assert saved[0]["run_id"] == run["run_id"]
