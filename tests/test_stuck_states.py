import threading

from fastapi.testclient import TestClient

from localrag import db
from localrag.api import routes_chat
from localrag.api.app import _recover_jobs, create_app
from localrag.ingest.pipeline import JobCancelled, index_source
from localrag.llm.engine import FakeEngine
from localrag.rag.embedder import HashEmbedder
from tests.conftest import HEADERS, TOKEN


def _source_row(settings, sid):
    return db.connect(settings.db_path).execute("SELECT state FROM sources WHERE id=?", (sid,)).fetchone()[0]


def test_cancelled_index_does_not_leave_source_indexing(settings, docs_dir, job_id):
    (docs_dir / "a.md").write_text("hello", encoding="utf-8")
    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                       (str(docs_dir),)).lastrowid
    cancel = threading.Event()
    cancel.set()
    try:
        index_source(settings, sid, HashEmbedder(384), job_id, cancel)
        raise AssertionError("expected JobCancelled")
    except JobCancelled:
        pass
    assert _source_row(settings, sid) == "new"


def test_startup_recovery_resets_stuck_rows(settings):
    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, state, created_at) VALUES ('/x','dir','indexing','now')").lastrowid
    conn.execute("INSERT INTO chats(id,title,created_at,updated_at) VALUES ('c1','t','now','now')")
    conn.execute("INSERT INTO messages(id,chat_id,seq,role,content,status,created_at) "
                 "VALUES ('m1','c1',1,'assistant','','streaming','now')")
    _recover_jobs(settings)
    assert _source_row(settings, sid) == "new"
    row = conn.execute("SELECT status, error FROM messages WHERE id='m1'").fetchone()
    assert row["status"] == "error" and row["error"] == "interrupted"


def test_retrieval_failure_marks_assistant_message_error(settings, monkeypatch):
    engine = FakeEngine()
    app = create_app(settings, TOKEN, engine=engine, embedder=HashEmbedder(384), load_model=False)

    def boom(*args, **kwargs):
        raise RuntimeError("index unreadable")

    monkeypatch.setattr(routes_chat, "_retrieve", boom)
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        r = c.post("/api/chat", json={"message": "hello"}, headers=HEADERS)
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "GENERATION_FAILED"
    rows = db.connect(settings.db_path).execute(
        "SELECT status, error FROM messages WHERE role='assistant'").fetchall()
    assert [tuple(r) for r in rows] == [("error", "index unreadable")]


def test_health_reports_busy_generation_and_job(settings):
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        app.state.cancels["msg:x"] = threading.Event()
        app.state.current_job_id = 42
        busy = c.get("/api/health", headers=HEADERS).json()["busy"]
        assert busy == {"generation": True, "job_id": 42}
        app.state.cancels.clear()
        app.state.current_job_id = None
        busy = c.get("/api/health", headers=HEADERS).json()["busy"]
        assert busy == {"generation": False, "job_id": None}


def test_delete_source_refused_while_index_job_runs(settings, docs_dir):
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        r = c.post("/api/sources", json={"path": str(docs_dir), "index_now": False}, headers=HEADERS)
        sid = r.json()["source"]["id"]
        db.connect(settings.db_path).execute(
            "INSERT INTO jobs(kind, status, created_at) VALUES ('index', 'running', 'now')")
        r = c.delete(f"/api/sources/{sid}", headers=HEADERS)
        assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_RUNNING"
        db.connect(settings.db_path).execute("UPDATE jobs SET status='succeeded'")
        assert c.delete(f"/api/sources/{sid}", headers=HEADERS).status_code == 204


def test_history_skips_turns_without_completed_reply(settings):
    from localrag.api.routes_chat import _history

    conn = db.connect(settings.db_path)
    conn.execute("INSERT INTO chats(id,title,created_at,updated_at) VALUES ('h','t','now','now')")
    rows = [
        (1, "user", "q1", "complete"), (2, "assistant", "a1", "complete"),
        (3, "user", "q2 cancelled", "complete"), (4, "assistant", "partial", "cancelled"),
        (5, "user", "q3", "complete"), (6, "assistant", "a3", "complete"),
    ]
    for seq, role, content, status in rows:
        conn.execute("INSERT INTO messages(id,chat_id,seq,role,content,status,created_at) "
                     "VALUES (?, 'h', ?, ?, ?, ?, 'now')", (f"m{seq}", seq, role, content, status))
    hist = _history(conn, "h", turns=4)
    assert [m["content"] for m in hist] == ["q1", "a1", "q3", "a3"]


def test_index_job_releases_heavy_slot_when_start_update_fails(client, settings, docs_dir, monkeypatch):
    import sqlite3
    import time

    from localrag.api import routes_sources

    (docs_dir / "a.md").write_text("hello", encoding="utf-8")
    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                       (str(docs_dir),)).lastrowid
    real_now = routes_sources.now_iso
    calls = {"n": 0}

    def flaky_now():
        calls["n"] += 1
        if calls["n"] == 2:  # call 1 is the jobs INSERT; call 2 is the running UPDATE in the job
            raise sqlite3.OperationalError("database is locked")
        return real_now()

    monkeypatch.setattr(routes_sources, "now_iso", flaky_now)
    r = client.post("/api/index", json={"source_ids": [sid]}, headers=HEADERS)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    deadline = time.monotonic() + 5
    while client.app.state.heavy.locked() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not client.app.state.heavy.locked()
    status = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()[0]
    assert status == "failed"
    assert f"job:{job_id}" not in client.app.state.cancels
