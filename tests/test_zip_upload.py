"""
Automated unit and API integration tests for Local Repository ZIP Upload,
security validation, file filtering, Java indexing, failure cleanup,
repository isolation, and GitHub URL / Local Path regression workflows.
"""

from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.api as api_mod
from src.api import app
from src.indexing.embeddings import EmbeddingBackend


class OfflineZipEmbedder(EmbeddingBackend):
    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for tok in text.lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % self._dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @property
    def dimension(self) -> int:
        return self._dim


def _make_zip_bytes(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def patched_embedder(monkeypatch: pytest.MonkeyPatch):
    embedder = OfflineZipEmbedder()
    monkeypatch.setattr("src.api.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.pipeline.get_embedding_backend", lambda *a, **kw: embedder)
    monkeypatch.setattr("src.indexing.incremental.get_embedding_backend", lambda *a, **kw: embedder)
    return embedder


def test_valid_zip_upload_and_successful_indexing(tmp_path: Path, patched_embedder) -> None:
    zip_bytes = _make_zip_bytes({
        "my-py-repo-main/auth/session.py": (
            'def validate_token(tok: str) -> bool:\n'
            '    """Check session token."""\n'
            '    return len(tok) > 4\n'
        ),
        "my-py-repo-main/README.md": "# My Py Repo\nAuthentication module docs.\n",
        "my-py-repo-main/config.yaml": "auth:\n  enabled: true\n",
    })
    persist_dir = str(tmp_path / "zip_valid_db")
    client = TestClient(app)

    res = client.post(
        "/api/index/zip",
        files={"file": ("my-py-repo-main.zip", zip_bytes, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["repo_name"] == "my-py-repo-main"
    assert body["files_discovered"] == 3

    status = client.get(f"/api/index/{body['job_id']}/status").json()
    assert status["status"] == "completed"
    assert status["stage"] == "completed"
    assert status["files_discovered"] == 3
    assert status["files_indexed"] == 3
    assert status["chunk_count"] >= 3

    manifest = json.loads((Path(persist_dir) / "index_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_type"] == "zip"
    assert manifest["repo_name"] == "my-py-repo-main"

    ask_res = client.post(
        "/api/ask",
        json={"question": "explain validate_token", "persist_dir": persist_dir, "no_llm": True},
    )
    assert ask_res.status_code == 200
    assert any(c["metadata"]["symbol_path"] == "validate_token" for c in ask_res.json()["chunks"])


def test_invalid_zip_extension_and_corrupt_archive(tmp_path: Path, patched_embedder) -> None:
    persist_dir = str(tmp_path / "zip_invalid_db")
    client = TestClient(app)

    bad_ext = client.post(
        "/api/index/zip",
        files={"file": ("repo.txt", b"not a zip", "text/plain")},
        data={"persist_dir": persist_dir},
    )
    assert bad_ext.status_code == 400

    corrupt = client.post(
        "/api/index/zip",
        files={"file": ("corrupt.zip", b"definitely not zip bytes", "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert corrupt.status_code == 400


def test_empty_zip_files_rejected(tmp_path: Path, patched_embedder) -> None:
    persist_dir = str(tmp_path / "zip_empty_db")
    client = TestClient(app)

    zero_byte = client.post(
        "/api/index/zip",
        files={"file": ("empty.zip", b"", "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert zero_byte.status_code == 400

    empty_archive = _make_zip_bytes({})
    no_entries = client.post(
        "/api/index/zip",
        files={"file": ("no_entries.zip", empty_archive, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert no_entries.status_code == 400


def test_zip_path_traversal_absolute_paths_and_symlinks_blocked(
    tmp_path: Path, patched_embedder
) -> None:
    persist_dir = str(tmp_path / "zip_security_db")
    client = TestClient(app)

    for bad_name in ("../../evil.py", "/etc/passwd", "C:\\Windows\\evil.py"):
        malicious_zip = _make_zip_bytes({bad_name: "print('pwned')\n"})
        res = client.post(
            "/api/index/zip",
            files={"file": ("evil.zip", malicious_zip, "application/zip")},
            data={"persist_dir": persist_dir},
        )
        assert res.status_code == 400

    # Symlink entry inside ZIP
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("repo/secret_link")
        info.create_system = 3  # Unix
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    symlink_res = client.post(
        "/api/index/zip",
        files={"file": ("symlink.zip", buf.getvalue(), "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert symlink_res.status_code == 400
    assert "symlink" in symlink_res.json()["detail"].lower()


def test_zip_oversized_upload_and_too_many_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_embedder
) -> None:
    persist_dir = str(tmp_path / "zip_limits_db")
    client = TestClient(app)

    # 1. Oversized upload (> 300 bytes compressed)
    monkeypatch.setattr("src.ingestion.zip_loader.MAX_ZIP_UPLOAD_BYTES", 300)
    incompressible = "".join(hashlib.sha256(f"line-{i}".encode()).hexdigest() for i in range(40))
    big_zip = _make_zip_bytes({"repo/big.py": f"DATA = '{incompressible}'\n"})
    assert len(big_zip) > 300
    over_res = client.post(
        "/api/index/zip",
        files={"file": ("big.zip", big_zip, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert over_res.status_code == 413

    # 2. Too many files (> 3)
    monkeypatch.setattr("src.ingestion.zip_loader.MAX_ZIP_UPLOAD_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr("src.ingestion.zip_loader.MAX_ZIP_FILES", 3)
    many_zip = _make_zip_bytes({
        "repo/f1.py": "a = 1\n",
        "repo/f2.py": "b = 2\n",
        "repo/f3.py": "c = 3\n",
        "repo/f4.py": "d = 4\n",
    })
    many_res = client.post(
        "/api/index/zip",
        files={"file": ("many.zip", many_zip, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert many_res.status_code == 400
    assert "file count" in many_res.json()["detail"].lower()


def test_zip_excludes_unsupported_binaries_and_ignored_dirs(
    tmp_path: Path, patched_embedder
) -> None:
    zip_bytes = _make_zip_bytes({
        "proj/src/app.py": "def main():\n    return 'ok'\n",
        "proj/docs/notes.txt": "Project usage notes.\n",
        "proj/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00binary",
        "proj/bin/tool.exe": b"MZ\x90\x00binary",
        "proj/node_modules/pkg/index.js": "function ignored() {}\n",
        "proj/__pycache__/app.cpython-310.pyc": b"\x00\x00bytecode",
        "proj/.git/config": "[core]\n\trepositoryformatversion = 0\n",
    })
    persist_dir = str(tmp_path / "zip_filter_db")
    client = TestClient(app)

    res = client.post(
        "/api/index/zip",
        files={"file": ("proj.zip", zip_bytes, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert res.status_code == 200
    assert res.json()["files_discovered"] == 2

    tree = client.get(f"/api/explorer/tree?persist_dir={persist_dir}").json()
    paths = {f["file_path"] for f in tree["files"]}
    assert paths == {"src/app.py", "docs/notes.txt"}


def test_zip_indexing_failure_sets_failed_status_and_cleans_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_embedder
) -> None:
    zip_bytes = _make_zip_bytes({"repo/app.py": "def run():\n    return 1\n"})
    persist_dir = str(tmp_path / "zip_fail_db")
    client = TestClient(app)

    captured_temp: list[Path] = []
    orig_extract = api_mod.extract_zip_safely

    def spy_extract(*args, **kwargs):
        extracted = orig_extract(*args, **kwargs)
        captured_temp.append(extracted.temp_dir)
        assert extracted.temp_dir.exists()
        return extracted

    monkeypatch.setattr("src.api.extract_zip_safely", spy_extract)

    def boom(*_args, **_kwargs):
        raise RuntimeError("Simulated ChromaDB failure")

    monkeypatch.setattr("src.api.build_index", boom)

    res = client.post(
        "/api/index/zip",
        files={"file": ("fail.zip", zip_bytes, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert res.status_code == 200
    job_id = res.json()["job_id"]

    status = client.get(f"/api/index/{job_id}/status").json()
    assert status["status"] == "failed"
    assert status["stage"] == "failed"
    assert "Simulated ChromaDB failure" in (status["error"] or "")
    assert captured_temp and not captured_temp[0].exists()


def test_multiple_repositories_do_not_mix_chunks(tmp_path: Path, patched_embedder) -> None:
    client = TestClient(app)
    shared_persist = str(tmp_path / "shared_repo_db")

    zip_a = _make_zip_bytes({
        "repo_alpha/alpha.py": "def alpha_only_fn():\n    return 'alpha'\n",
    })
    res_a = client.post(
        "/api/index/zip",
        files={"file": ("repo_alpha.zip", zip_a, "application/zip")},
        data={"persist_dir": shared_persist},
    )
    assert res_a.status_code == 200
    assert client.get(f"/api/index/{res_a.json()['job_id']}/status").json()["status"] == "completed"

    zip_b = _make_zip_bytes({
        "repo_beta/beta.py": "def beta_only_fn():\n    return 'beta'\n",
    })
    res_b = client.post(
        "/api/index/zip",
        files={"file": ("repo_beta.zip", zip_b, "application/zip")},
        data={"persist_dir": shared_persist},
    )
    assert res_b.status_code == 200
    assert client.get(f"/api/index/{res_b.json()['job_id']}/status").json()["status"] == "completed"

    tree = client.get(f"/api/explorer/tree?persist_dir={shared_persist}").json()
    symbols = {s["symbol_path"] for s in tree["symbols"]}
    assert "beta_only_fn" in symbols
    assert "alpha_only_fn" not in symbols

    # Separate persist_dir keeps Repo A isolated from Repo B
    isolated_a = str(tmp_path / "isolated_alpha_db")
    res_a2 = client.post(
        "/api/index/zip",
        files={"file": ("repo_alpha.zip", zip_a, "application/zip")},
        data={"persist_dir": isolated_a},
    )
    assert res_a2.status_code == 200
    tree_a = client.get(f"/api/explorer/tree?persist_dir={isolated_a}").json()
    assert {s["symbol_path"] for s in tree_a["symbols"]} == {"alpha_only_fn"}


def test_java_repository_zip_upload_and_ast_indexing(tmp_path: Path, patched_embedder) -> None:
    java_zip = _make_zip_bytes({
        "java-service/src/com/example/AuthService.java": (
            "package com.example;\n\n"
            "public class AuthService {\n"
            "    public boolean verify(String token) {\n"
            "        return token != null && token.length() > 3;\n"
            "    }\n"
            "}\n"
        ),
        "java-service/src/com/example/UserController.java": (
            "package com.example;\n\n"
            "import com.example.AuthService;\n\n"
            "public class UserController {\n"
            "    public boolean login(String token) {\n"
            "        AuthService svc = new AuthService();\n"
            "        return svc.verify(token);\n"
            "    }\n"
            "}\n"
        ),
    })
    persist_dir = str(tmp_path / "java_zip_db")
    client = TestClient(app)

    res = client.post(
        "/api/index/zip",
        files={"file": ("java-service.zip", java_zip, "application/zip")},
        data={"persist_dir": persist_dir},
    )
    assert res.status_code == 200
    job_id = res.json()["job_id"]
    status = client.get(f"/api/index/{job_id}/status").json()
    assert status["status"] == "completed"
    assert status["files_indexed"] == 2

    tree = client.get(f"/api/explorer/tree?persist_dir={persist_dir}").json()
    syms = {s["symbol_path"] for s in tree["symbols"]}
    assert "AuthService" in syms
    assert "AuthService.verify" in syms
    assert "UserController" in syms
    assert "UserController.login" in syms


def test_existing_github_url_and_local_path_workflows_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_embedder
) -> None:
    client = TestClient(app)
    sample_repo = Path(__file__).resolve().parent.parent / "examples" / "sample_repo"

    # 1. Existing Local Path workflow
    local_db = str(tmp_path / "local_reg_db")
    local_res = client.post(
        "/api/index",
        json={"repo_path": str(sample_repo), "persist_dir": local_db, "incremental": False},
    )
    assert local_res.status_code == 200
    local_status = client.get(f"/api/index/{local_res.json()['job_id']}/status").json()
    assert local_status["status"] == "completed"
    assert local_status["file_count"] == 2

    # 2. Existing GitHub URL workflow (clone_repo mocked offline)
    cloned_target = tmp_path / "cloned_sample"
    cloned_target.mkdir()
    (cloned_target / "main.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    monkeypatch.setattr("src.api.clone_repo", lambda url, dest: cloned_target)

    git_db = str(tmp_path / "git_reg_db")
    git_res = client.post(
        "/api/index",
        json={"repo_url": "https://github.com/example/cloned_sample", "persist_dir": git_db, "incremental": True},
    )
    assert git_res.status_code == 200
    git_status = client.get(f"/api/index/{git_res.json()['job_id']}/status").json()
    assert git_status["status"] == "completed"
    assert git_status["file_count"] == 1

    # 3. Frontend contains Upload ZIP UI controls
    app_js = client.get("/static/app.js").text
    assert "Upload ZIP" in app_js
    assert "Upload and Index" in app_js
    assert "/api/index/zip" in app_js
