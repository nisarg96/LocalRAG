import sys

import pytest
from fastapi.testclient import TestClient

from localrag import db
from localrag.api.app import create_app
from localrag.ingest.pipeline import index_source
from localrag.llm.engine import FakeEngine
from localrag.rag.embedder import HashEmbedder
from tests.conftest import HEADERS, TOKEN


def _client(settings):
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
    return TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}")


def test_include_patterns_limit_indexed_files(settings, docs_dir, job_id):
    (docs_dir / "a.md").write_text("markdown text", encoding="utf-8")
    (docs_dir / "b.txt").write_text("plain text", encoding="utf-8")
    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, include_json, created_at) VALUES (?, 'dir', ?, 'now')",
                       (str(docs_dir), '["*.md"]')).lastrowid
    stats = index_source(settings, sid, HashEmbedder(384), job_id)
    assert stats["indexed"] == 1
    names = {r[0] for r in conn.execute("SELECT rel_path FROM documents")}
    assert names == {"a.md"}


def test_overlapping_source_rejected_with_409(settings, docs_dir):
    nested = docs_dir / "sub"
    nested.mkdir()
    with _client(settings) as c:
        assert c.post("/api/sources", json={"path": str(docs_dir), "index_now": False}, headers=HEADERS).status_code == 201
        r = c.post("/api/sources", json={"path": str(nested), "index_now": False}, headers=HEADERS)
        assert r.status_code == 409 and r.json()["error"]["code"] == "ALREADY_EXISTS"
        assert "source_id" in r.json()["error"]["details"]
        parent = docs_dir.parent
        r = c.post("/api/sources", json={"path": str(parent), "index_now": False}, headers=HEADERS)
        assert r.status_code == 409


def test_parent_folder_does_not_index_data_dir(settings, tmp_path_factory, job_id, monkeypatch):
    # A parent folder that contains the app data dir must not index the app's own logs and DB.
    from localrag.config import Settings

    parent = tmp_path_factory.mktemp("parent")
    data = parent / "appdata"
    data.mkdir()
    (parent / "notes.md").write_text("real notes", encoding="utf-8")
    (data / "app.log").write_text("internal log line", encoding="utf-8")
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: data))

    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                       (str(parent),)).lastrowid
    index_source(settings, sid, HashEmbedder(384), job_id)
    names = {r[0] for r in conn.execute("SELECT rel_path FROM documents")}
    assert names == {"notes.md"}


def test_pick_returns_path_or_none_on_cancel(client, monkeypatch):
    from localrag.api import routes_pick
    import subprocess as sp

    class Done:
        returncode = 0
        stdout = "/Users/me/Notes/\n"
        stderr = ""

    monkeypatch.setattr(routes_pick.subprocess, "run", lambda *a, **k: Done())
    r = client.post("/api/pick?kind=folder", headers=HEADERS)
    assert r.status_code == 200 and r.json() == {"path": "/Users/me/Notes"}

    class Cancel:
        returncode = 1
        stdout = ""
        stderr = "execution error: User canceled. (-128)"

    monkeypatch.setattr(routes_pick.subprocess, "run", lambda *a, **k: Cancel())
    assert client.post("/api/pick?kind=file", headers=HEADERS).json() == {"path": None}
    assert client.post("/api/pick?kind=bogus", headers=HEADERS).status_code == 422


def test_add_source_refused_by_busy_job_leaves_no_row(client, settings, docs_dir):
    client.app.state.heavy.acquire()
    try:
        r = client.post("/api/sources", json={"path": str(docs_dir), "index_now": True}, headers=HEADERS)
    finally:
        client.app.state.heavy.release()
    assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_RUNNING"
    conn = db.connect(settings.db_path)
    left = conn.execute("SELECT COUNT(*) FROM sources WHERE path NOT LIKE 'localrag://%'").fetchone()[0]
    assert left == 0
    r = client.post("/api/sources", json={"path": str(docs_dir), "index_now": False}, headers=HEADERS)
    assert r.status_code == 201


def test_credential_folders_are_not_sources(tmp_path):
    import os

    from localrag.security import is_forbidden_source

    for p in ("~/.ssh", "~/.ssh/keys", "~/.gnupg", "~/.aws", "~/Library/Keychains"):
        assert is_forbidden_source(os.path.expanduser(p), str(tmp_path / "data"), str(tmp_path / "proj")) is not None


def test_ordinary_home_folder_is_allowed(tmp_path):
    import os

    from localrag.security import is_forbidden_source

    assert is_forbidden_source(os.path.expanduser("~/Documents"), str(tmp_path / "data"),
                               str(tmp_path / "proj")) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="case-insensitive filesystem check is macOS-only")
def test_case_variant_of_data_dir_is_forbidden(tmp_path):
    from localrag.security import is_forbidden_source

    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    proj = tmp_path / "proj"
    proj.mkdir()
    assert is_forbidden_source(str(tmp_path / "DATA"), str(data), str(proj)) is not None
    assert is_forbidden_source(str(tmp_path / "DATA" / "SUB"), str(data), str(proj)) is not None


@pytest.mark.skipif(sys.platform != "darwin", reason="case-insensitive filesystem check is macOS-only")
def test_case_variant_of_project_root_is_forbidden(tmp_path):
    from localrag.security import is_forbidden_source

    proj = tmp_path / "proj"
    proj.mkdir()
    assert is_forbidden_source(str(tmp_path / "PROJ"), str(tmp_path / "data"), str(proj)) is not None


def test_sibling_sharing_data_dir_name_prefix_is_allowed(tmp_path):
    from localrag.security import is_forbidden_source

    data = tmp_path / "data"
    data.mkdir()
    sibling = tmp_path / "data-other"
    sibling.mkdir()
    assert is_forbidden_source(str(sibling), str(data), str(tmp_path / "proj")) is None


def test_index_with_empty_source_ids_indexes_nothing(client, settings, docs_dir):
    import time

    (docs_dir / "a.txt").write_text("alpha", encoding="utf-8")
    r = client.post("/api/sources", json={"path": str(docs_dir), "index_now": False}, headers=HEADERS)
    assert r.status_code == 201
    job_id = client.post("/api/index", json={"source_ids": []}, headers=HEADERS).json()["job_id"]
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}", headers=HEADERS).json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert job["status"] == "succeeded"
    assert db.connect(settings.db_path).execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_parent_folder_does_not_index_credential_folders(settings, tmp_path_factory, job_id, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / "Library" / "Keychains" / "notes.txt").write_text("secret", encoding="utf-8")
    (home / "todo.md").write_text("buy milk", encoding="utf-8")
    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                       (str(home),)).lastrowid
    index_source(settings, sid, HashEmbedder(384), job_id)
    names = {r[0] for r in conn.execute("SELECT rel_path FROM documents")}
    assert names == {"todo.md"}
