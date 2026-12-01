import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localrag import model_loader
from localrag.api import routes_models, routes_progress
from localrag.config import Settings
from localrag.errors import install_handlers
from localrag.llm.engine import FakeEngine
from localrag.models_progress import STATES, reset_tracker_for_tests
from localrag.rag.embedder import HashEmbedder
from localrag.security import LocalOnlyMiddleware

TOKEN = "test-token"
PORT = 8765
HEADERS = {"X-LocalRAG-Token": TOKEN}
MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
SNAPSHOT_KEYS = {
    "state", "message", "model_id", "offline", "current_repo", "current_file", "bytes_done", "bytes_total",
    "percent", "files_done", "files_total", "files", "error", "started_at", "updated_at",
}


@pytest.fixture()
def tracker():
    return reset_tracker_for_tests()


@pytest.fixture()
def app(tracker):
    app = FastAPI()
    install_handlers(app)
    app.add_middleware(LocalOnlyMiddleware, token=TOKEN, port=PORT)
    app.include_router(routes_progress.router, prefix="/api")
    app.state.settings = Settings()
    app.state.engine = FakeEngine()
    app.state.train = SimpleNamespace(running=False)
    app.state.heavy = threading.Lock()
    app.state.cancels = {}
    app.state.background = set()
    return app


@pytest.fixture()
def client(app):
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c


def test_progress_requires_token(client):
    r = client.get("/api/models/progress")
    assert r.status_code == 403 and r.json()["error"]["code"] == "BAD_TOKEN"
    r = client.get("/api/models/progress", headers={"X-LocalRAG-Token": "wrong"})
    assert r.status_code == 403


def test_progress_shape(client):
    r = client.get("/api/models/progress", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == SNAPSHOT_KEYS
    assert body["state"] in STATES
    assert isinstance(body["files"], list)
    assert isinstance(body["files_done"], int) and isinstance(body["updated_at"], float)


def test_progress_reflects_tracker(client, tracker):
    tracker.begin(MODEL, offline=False)
    tracker.set_state("downloading")
    tracker.add_file("r", "model.safetensors", 100, cached=False)
    tracker.start_file("r", "model.safetensors")
    tracker.advance("r", "model.safetensors", 40)
    body = client.get("/api/models/progress", headers=HEADERS).json()
    assert body["state"] == "downloading"
    assert body["current_file"] == "model.safetensors"
    assert body["percent"] == 40.0


def test_retry_not_failed_is_409(client):
    r = client.post("/api/models/progress/retry", headers=HEADERS)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "NOT_FAILED"


def test_retry_busy_is_409(client, tracker, app):
    tracker.begin(MODEL, offline=False)
    tracker.fail("boom")
    app.state.cancels["msg:1"] = threading.Event()
    r = client.post("/api/models/progress/retry", headers=HEADERS)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "JOB_RUNNING"


def test_select_blocked_during_download(client, tracker, app):
    tracker.begin(MODEL, offline=False)
    tracker.set_state("downloading")
    assert routes_models._busy(app) == "a model download is in progress"
    r = client.post("/api/models/progress/retry", headers=HEADERS)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "JOB_RUNNING"


def test_retry_schedules_load(client, tracker, app, monkeypatch):
    tracker.begin(MODEL, offline=False)
    tracker.fail("boom")
    calls = []
    ran = threading.Event()

    async def fake_load(app_arg, model_id):
        calls.append((app_arg, model_id))
        ran.set()

    monkeypatch.setattr(routes_models, "_load", fake_load)
    r = client.post("/api/models/progress/retry", headers=HEADERS)
    assert r.status_code == 202
    assert r.json() == {"state": "queued", "model": app.state.settings.model.id}
    # the load is a background task on the app's loop; wait for it instead of assuming timing
    assert ran.wait(timeout=10)
    assert calls == [(app, app.state.settings.model.id)]


class _FailingEngine(FakeEngine):
    async def load(self, adapter_path=None, adapter=None):
        raise RuntimeError("boom")


def _stub_app(settings, engine):
    return SimpleNamespace(state=SimpleNamespace(settings=settings, engine=engine, embedder=HashEmbedder(384)))


def _fake_prefetch(tracker_obj, model_id, repos, **kw):
    tracker_obj.begin(model_id, offline=True)
    tracker_obj.set_state("loading")


def test_load_with_progress_success(settings, tracker, monkeypatch):
    monkeypatch.setattr(model_loader, "prefetch", _fake_prefetch)
    app = _stub_app(settings, FakeEngine())
    asyncio.run(model_loader.load_with_progress(app, MODEL, tracker=tracker))
    assert tracker.snapshot().state == "ready"
    assert (settings.data_dir / "models_ready.json").exists()


def test_load_with_progress_failure(settings, tracker, monkeypatch):
    monkeypatch.setattr(model_loader, "prefetch", _fake_prefetch)
    engine = _FailingEngine()
    app = _stub_app(settings, engine)
    asyncio.run(model_loader.load_with_progress(app, MODEL, error_prefix=True, tracker=tracker))
    snap = tracker.snapshot()
    assert snap.state == "error"
    assert snap.error == f"{MODEL}: boom"
    assert engine.state.state == "error"
    assert engine.state.error == f"{MODEL}: boom"
