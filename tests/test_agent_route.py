import json

import pytest

from localrag.agent import backend as backend_mod
from localrag.api import routes_agent
from localrag.agent.backend import EngineBackend
from tests.conftest import HEADERS


class Canned:
    name = "canned"

    def __init__(self, replies):
        self.replies = list(replies)

    async def complete(self, messages, *, max_tokens, temperature):
        return self.replies.pop(0)

    async def aclose(self):
        return None


def _events(text):
    out = []
    for block in text.replace("\r\n", "\n").strip().split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if name:
            out.append((name, data))
    return out


@pytest.fixture()
def project(tmp_path, settings, monkeypatch):
    (tmp_path / "notes.txt").write_text("alpha beta\n")
    monkeypatch.setattr(settings.agent.__class__, "project_root", "", raising=False)
    monkeypatch.setattr(routes_agent, "ROOT", tmp_path)
    return tmp_path


def test_plan_run_streams_events(client, project, monkeypatch):
    monkeypatch.setattr(routes_agent, "_make_backend",
                        lambda app: Canned(['{"tool": "grep", "args": {"pattern": "alpha"}}', '{"final": "Goal: read notes"}']))
    r = client.post("/api/agent/run", json={"task": "find alpha"}, headers=HEADERS)
    assert r.status_code == 200
    names = [n for n, _ in _events(r.text)]
    assert names == ["step", "tool_call", "tool_result", "step", "final"]
    final = _events(r.text)[-1][1]
    assert final["text"] == "Goal: read notes"


def test_manual_mode_is_refused(client, project):
    r = client.post("/api/agent/run", json={"task": "edit", "mode": "manual"}, headers=HEADERS)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MODE_NOT_AVAILABLE"


def test_auto_mode_is_refused(client, project):
    r = client.post("/api/agent/run", json={"task": "edit", "mode": "auto"}, headers=HEADERS)
    assert r.status_code == 400


def test_engine_not_ready_is_503(client, project, monkeypatch):
    client.app.state.engine.state.state = "loading"
    try:
        r = client.post("/api/agent/run", json={"task": "t"}, headers=HEADERS)
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "MODEL_NOT_READY"
    finally:
        client.app.state.engine.state.state = "ready"


def test_hosted_backend_is_refused(client, project, monkeypatch):
    client.app.state.settings.agent.backend = "openai"
    client.app.state.settings.agent.openai_base_url = "https://api.example.com/v1"
    try:
        r = client.post("/api/agent/run", json={"task": "t"}, headers=HEADERS)
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "BACKEND_NOT_LOCAL"
    finally:
        client.app.state.settings.agent.backend = "mlx"


def test_requires_token(client, project):
    r = client.post("/api/agent/run", json={"task": "t"})
    assert r.status_code == 403


def test_default_engine_backend_used_for_mlx(client, project):
    from localrag.api.routes_agent import _make_backend

    b = _make_backend(client.app)
    assert isinstance(b, EngineBackend)


def test_run_is_registered_while_streaming_and_removed_after(client, project, monkeypatch):
    seen: list[list[str]] = []

    class Registered(Canned):
        async def complete(self, messages, *, max_tokens, temperature):
            seen.append([k for k in client.app.state.cancels if k.startswith("agent:")])
            return self.replies.pop(0)

    monkeypatch.setattr(routes_agent, "_make_backend", lambda app: Registered(['{"final": "done"}']))
    r = client.post("/api/agent/run", json={"task": "say done"}, headers=HEADERS)
    assert r.status_code == 200
    assert len(seen) == 1 and len(seen[0]) == 1
    assert not any(k.startswith("agent:") for k in client.app.state.cancels)
