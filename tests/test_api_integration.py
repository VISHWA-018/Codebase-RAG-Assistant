"""
Full FastAPI & frontend integration tests for CodeMind AI.
"""

import hashlib
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api import app
from src.indexing.embeddings import EmbeddingBackend


class DeterministicTestEmbedder(EmbeddingBackend):
    def __init__(self, dim: int = 16):
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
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


def test_full_api_and_frontend_integration(tmp_path, monkeypatch):
    embedder = DeterministicTestEmbedder()
    monkeypatch.setattr("src.api.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.incremental.get_embedding_backend", lambda *a, **kw: embedder)

    client = TestClient(app)

    # 1. Frontend routes
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "CodeMind AI" in root_res.text

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert "DependencyGraphView" in js_res.text

    # 2. Security: reject unsafe git URL & path traversal
    bad_url_res = client.post("/api/index", json={"repo_url": "file:///etc/passwd", "persist_dir": str(tmp_path / "db")})
    assert bad_url_res.status_code == 400

    bad_flag_res = client.post("/api/index", json={"repo_url": "--upload-pack=evil", "persist_dir": str(tmp_path / "db")})
    assert bad_flag_res.status_code == 400

    # 3. Index sample_repo
    sample_repo = Path(__file__).resolve().parent.parent / "examples" / "sample_repo"
    persist_dir = str(tmp_path / "codemind_db")

    idx_res = client.post(
        "/api/index",
        json={"repo_path": str(sample_repo), "persist_dir": persist_dir, "incremental": True},
    )
    assert idx_res.status_code == 200
    job_id = idx_res.json()["job_id"]

    status_res = client.get(f"/api/index/{job_id}/status")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "completed"
    assert status_res.json()["file_count"] == 2

    # 4. Indexing history
    hist_res = client.get(f"/api/indexing/history?persist_dir={persist_dir}")
    assert hist_res.status_code == 200
    assert len(hist_res.json()["history"]) == 1

    # 5. Overview & Explorer
    ov_res = client.get(f"/api/overview?persist_dir={persist_dir}")
    assert ov_res.status_code == 200
    assert ov_res.json()["file_count"] == 2
    assert "python" in ov_res.json()["languages"]

    tree_res = client.get(f"/api/explorer/tree?persist_dir={persist_dir}")
    assert tree_res.status_code == 200
    assert len(tree_res.json()["files"]) == 2

    file_res = client.get(f"/api/explorer/file?persist_dir={persist_dir}&file_path=auth/session.py")
    assert file_res.status_code == 200
    assert "validate_session_token" in file_res.json()["content"]

    trav_res = client.get(f"/api/explorer/file?persist_dir={persist_dir}&file_path=../../etc/passwd")
    assert trav_res.status_code in (400, 404)

    # 6. Ask & Explain (no_llm / static fallback works without API key)
    ask_res = client.post(
        "/api/ask",
        json={"question": "what calls validate_session_token", "persist_dir": persist_dir, "no_llm": True},
    )
    assert ask_res.status_code == 200
    assert ask_res.json()["retrieval_strategy"] == "dependency"
    assert len(ask_res.json()["chunks"]) >= 1

    explain_res = client.post(
        "/api/explain",
        json={"target": "SessionManager.validate_session_token", "persist_dir": persist_dir, "use_llm": False},
    )
    assert explain_res.status_code == 200
    assert "validate_session_token" in explain_res.json()["explanation"]

    # 7. Dependency Graph & Node Inspect
    graph_res = client.get(f"/api/graph?persist_dir={persist_dir}")
    assert graph_res.status_code == 200
    nodes = graph_res.json()["nodes"]
    assert len(nodes) >= 4
    first_node_id = nodes[0]["id"]
    node_res = client.get(f"/api/graph/node/{first_node_id}?persist_dir={persist_dir}")
    assert node_res.status_code == 200
    assert "code" in node_res.json()

    # 8. Change Impact Analyzer
    imp_res = client.post(
        "/api/impact",
        json={"target": "SessionManager.validate_session_token", "persist_dir": persist_dir, "max_depth": 4},
    )
    assert imp_res.status_code == 200
    assert imp_res.json()["summary"]["direct_count"] >= 1

    # 9. Duplicate Detector
    dup_res = client.post("/api/duplicates", json={"persist_dir": persist_dir})
    assert dup_res.status_code == 200
    assert "clusters" in dup_res.json()

    # 10. Test Recommendations
    test_rec_res = client.post(
        "/api/tests/recommend",
        json={"persist_dir": persist_dir, "target": "SessionManager.validate_session_token"},
    )
    assert test_rec_res.status_code == 200
    assert len(test_rec_res.json()["pytest_templates"]) == 1

    # 11. RAG Evaluation
    eval_ds_res = client.get(f"/api/eval/dataset?persist_dir={persist_dir}")
    assert eval_ds_res.status_code == 200
    assert len(eval_ds_res.json()["dataset"]) >= 1

    eval_run_res = client.post(
        "/api/eval/run",
        json={"persist_dir": persist_dir, "strategies": ["auto", "bm25"], "top_k": 4},
    )
    assert eval_run_res.status_code == 200
    assert len(eval_run_res.json()["strategies"]) == 2

    eval_hist_res = client.get(f"/api/eval/history?persist_dir={persist_dir}")
    assert eval_hist_res.status_code == 200
    assert len(eval_hist_res.json()["runs"]) == 1

    # 12. Architecture Generator
    arch_res = client.post("/api/architecture", json={"persist_dir": persist_dir})
    assert arch_res.status_code == 200
    assert "flowchart TD" in arch_res.json()["diagrams"]["system_flowchart"]

    # 13. Settings API masks keys (never returns raw key)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-1234567890")
    set_res = client.get("/api/settings")
    assert set_res.status_code == 200
    assert set_res.json()["anthropic_configured"] is True
    assert "1234567890" not in set_res.json()["anthropic_key_masked"]
