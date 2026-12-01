import pytest
from fastapi.testclient import TestClient

from localrag import db
from localrag.api.app import create_app
from localrag.config import Settings
from localrag.llm.engine import FakeEngine
from localrag.rag.embedder import HashEmbedder

TOKEN = "test-token"
HEADERS = {"X-LocalRAG-Token": TOKEN}


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    s = Settings()
    monkeypatch.setattr(Settings, "db_path", property(lambda self: tmp_path / "app.db"))
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    db.migrate(s.db_path)
    return s


@pytest.fixture()
def docs_dir(tmp_path_factory):
    # Outside the app data dir, which is refused as a source.
    return tmp_path_factory.mktemp("docs")


@pytest.fixture()
def client(settings):
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        yield c


@pytest.fixture()
def job_id(settings):
    conn = db.connect(settings.db_path)
    cur = conn.execute("INSERT INTO jobs(kind, status, created_at) VALUES ('index', 'running', 'now')")
    return cur.lastrowid


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.01):
    import time

    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"condition not met within {timeout}s")
        time.sleep(interval)


def pytest_pyfunc_call(pyfuncitem):
    """Run `async def` tests on a fresh event loop (the project has no async pytest plugin)."""
    import asyncio
    import inspect

    if inspect.iscoroutinefunction(pyfuncitem.obj):
        names = pyfuncitem._fixtureinfo.argnames
        asyncio.run(pyfuncitem.obj(**{n: pyfuncitem.funcargs[n] for n in names}))
        return True
    return None
