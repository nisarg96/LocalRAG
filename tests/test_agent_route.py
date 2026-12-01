import json

from localrag.agent.backend import EngineBackend
from localrag.agent.contracts import Mode, Role
from tests.conftest import HEADERS, ScriptedBackend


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


def test_legacy_run_streams_until_stopped(agent_client):
    agent_client.backends["planner"] = ScriptedBackend([
        '{"tool": "read_file", "args": {"path": "app.py"}}',
        '{"final": "Goal: read app"}',
    ])
    r = agent_client.post("/api/agent/run", json={"task": "read app", "mode": "plan"}, headers=HEADERS)
    assert r.status_code == 200
    names = [n for n, _ in _events(r.text)]
    assert names[-2:] == ["final", "stopped"]


def test_legacy_run_accepts_manual_mode(agent_client):
    agent_client.backends["editor"] = ScriptedBackend(['{"final": "Goal: nothing to change"}'])  # manual runs use the editor role
    r = agent_client.post("/api/agent/run", json={"task": "plan only", "mode": "manual"}, headers=HEADERS)
    assert r.status_code == 200
    names = [n for n, _ in _events(r.text)]
    assert "final" in names and names[-1] == "stopped"


def test_engine_not_ready_is_503(agent_client):
    app = agent_client.app
    app.state.agent_backend_factory = None
    app.state.engine.state.state = "loading"
    try:
        r = agent_client.post("/api/agent/runs", json={"task": "t"}, headers=HEADERS)
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "MODEL_NOT_READY"
    finally:
        app.state.engine.state.state = "ready"
        app.state.agent_backend_factory = agent_client.backend_factory


def test_hosted_backend_is_refused(agent_client):
    app = agent_client.app
    app.state.agent_backend_factory = None
    app.state.settings.agent.backend = "openai"
    app.state.settings.agent.openai_base_url = "https://api.example.com/v1"
    try:
        r = agent_client.post("/api/agent/runs", json={"task": "t"}, headers=HEADERS)
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "BACKEND_NOT_LOCAL"
    finally:
        app.state.settings.agent.backend = "mlx"
        app.state.agent_backend_factory = agent_client.backend_factory


async def test_default_engine_backend_used_for_mlx(agent_client):
    app = agent_client.app
    app.state.agent_backend_factory = None
    try:
        deps = app.state.agent.deps_factory("0" * 32, Mode.PLAN)

        async def emit(event):
            return None

        async with deps.models.use(Role.PLANNER, emit) as backend:
            assert isinstance(backend, EngineBackend)
    finally:
        app.state.agent_backend_factory = agent_client.backend_factory


def test_run_is_registered_while_streaming_and_removed_after(agent_client):
    seen: list[list[str]] = []
    app = agent_client.app

    class Registered(ScriptedBackend):
        async def complete(self, messages, *, max_tokens, temperature):
            seen.append([k for k in app.state.cancels if k.startswith("agent:")])
            return await super().complete(messages, max_tokens=max_tokens, temperature=temperature)

    agent_client.backends["planner"] = Registered(['{"final": "done"}'])
    r = agent_client.post("/api/agent/run", json={"task": "say done", "mode": "plan"}, headers=HEADERS)
    assert r.status_code == 200
    assert len(seen) == 1 and len(seen[0]) == 1
    assert not any(k.startswith("agent:") for k in app.state.cancels)


def test_paused_while_training_423(agent_client, monkeypatch):
    from localrag.train.manager import TrainManager

    monkeypatch.setattr(TrainManager, "running", property(lambda self: True))
    r = agent_client.post("/api/agent/runs", json={"task": "t"}, headers=HEADERS)
    assert r.status_code == 423
    assert r.json()["error"]["code"] == "AGENT_PAUSED_TRAINING"


def test_bad_mode_422(agent_client):
    r = agent_client.post("/api/agent/runs", json={"task": "t", "mode": "bogus"}, headers=HEADERS)
    assert r.status_code == 422
