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
    s.agent.skills_user_dir = ""  # tests never read the real home folder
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


class ScriptedBackend:
    """Stands in for a model role. Items: a reply string, an Exception (raised), or ("delay", seconds, reply).
    With repeat_last, the last item is returned again once the list is used up."""

    name = "scripted"
    label = "scripted:test"

    def __init__(self, replies, *, repeat_last: bool = False):
        self.replies = list(replies)
        self.repeat_last = repeat_last
        self.seen: list[list[dict]] = []

    def _next(self):
        if not self.replies:
            raise AssertionError("scripted backend has no reply left")
        if self.repeat_last and len(self.replies) == 1:
            return self.replies[0]
        return self.replies.pop(0)

    async def complete(self, messages, *, max_tokens, temperature):
        import asyncio

        self.seen.append([dict(m) for m in messages])
        item = self._next()
        if isinstance(item, tuple) and item and item[0] == "delay":
            _, seconds, reply = item
            await asyncio.sleep(seconds)
            return reply
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self):
        return None


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.01):
    import time

    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"condition not met within {timeout}s")
        time.sleep(interval)


@pytest.fixture()
def agent_project(tmp_path_factory):
    # Outside tmp_path: tmp_path is the app data dir in tests.
    root = tmp_path_factory.mktemp("project")
    (root / "app.py").write_text("def add(a, b):\n    return a + b\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_app.py").write_text(
        "from app import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    (root / "notes.txt").write_text("alpha beta\n")
    (root / ".env").write_text("TOKEN=x\n")
    return root


def approve_project_code(db_path, project):
    """The user reviewed the project's current code files before the test: trust their content."""
    from localrag.agent.store import SqliteRunStore
    from localrag.agent.trust import SCANNER, project_key
    manifest = SCANNER.scan(project, prune_top=())
    SqliteRunStore(db_path).trust(project_key(project), manifest or {}, source="approved_command", run_id=None)


def make_agent_app(settings, project, factory):
    settings.agent.project_root = str(project)
    settings.agent.verify_argv = ["python", "-m", "pytest", "-q"]
    settings.agent.review_edits = False
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
    app.state.agent_backend_factory = factory
    return app


@pytest.fixture()
def agent_client(settings, agent_project):
    backends: dict[str, ScriptedBackend] = {}

    def factory(spec):
        return backends[spec.role.value]  # a KeyError here means the test did not script that role

    approve_project_code(settings.db_path, agent_project)
    app = make_agent_app(settings, agent_project, factory)
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        c.backends = backends
        c.backend_factory = factory
        yield c


def pytest_pyfunc_call(pyfuncitem):
    """Run `async def` tests on a fresh event loop (the project has no async pytest plugin)."""
    import asyncio
    import inspect

    if inspect.iscoroutinefunction(pyfuncitem.obj):
        names = pyfuncitem._fixtureinfo.argnames
        asyncio.run(pyfuncitem.obj(**{n: pyfuncitem.funcargs[n] for n in names}))
        return True
    return None
