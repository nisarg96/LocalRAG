from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from localrag.agent import wiring
from localrag.agent.contracts import Mode, Role
from localrag.agent.store import SqliteRunStore
from localrag.config import AgentCfg, Settings, load_settings
from localrag.errors import AppError
from tests.conftest import HEADERS, ScriptedBackend, make_agent_app


def test_config_defaults_valid():
    s = Settings()
    assert s.agent.default_mode == "manual"
    loaded = load_settings()  # the committed config.yaml must load too
    assert loaded.agent.max_steps == 25


@pytest.mark.parametrize("prefix", [
    ["python"],
    ["python", "-m"],
    ["python", "-c"],
    ["python", "-m", "pip"],
    ["bash"],
    ["git", "push"],
])
def test_config_rejects_wide_allowlists(prefix):
    with pytest.raises(ValidationError):
        AgentCfg(commands={"allow": [prefix]})


def test_role_specs_and_budget_mapping():
    cfg = AgentCfg(max_steps=7, max_tokens=500, temperature=0.3,
                   roles={"planner": {"backend": "openai", "model": "m1"}})
    specs = wiring.role_specs(cfg)
    assert specs[Role.PLANNER].backend == "openai"
    assert specs[Role.PLANNER].model == "m1"
    assert specs[Role.EDITOR].backend == "mlx"
    budget = wiring.budget(cfg)
    assert budget.max_steps == 7
    assert budget.max_tokens_per_reply == 500
    assert budget.temperature == 0.3


def test_verify_argv_must_be_allowlisted():
    with pytest.raises(ValidationError):
        AgentCfg(verify_argv=["python", "-m", "pip", "list"])


def test_workspace_refuses_data_dir(agent_client, settings):
    inside = settings.data_dir / "inside"
    inside.mkdir()
    agent_client.app.state.settings.agent.project_root = str(inside)
    r = agent_client.post("/api/agent/runs", json={"task": "t"}, headers=HEADERS)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "WORKSPACE_INVALID"


def test_chat_refused_while_model_borrowed(client):
    client.app.state.agent_model_override = "some/other-model"
    try:
        r = client.post("/api/chat", json={"message": "hi"}, headers=HEADERS)
        assert r.status_code == 409
        assert r.json()["error"]["code"] == "MODEL_BORROWED"
    finally:
        client.app.state.agent_model_override = None


def test_startup_marks_interrupted_runs(settings, agent_project):
    run_id = "a" * 32
    store = SqliteRunStore(settings.db_path)
    store.create_run(run_id, task="t", mode=Mode.PLAN, project_root=str(agent_project), roles={}, budget={})
    store.update_run(run_id, status="running")

    app = make_agent_app(settings, agent_project, lambda spec: ScriptedBackend([]))
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        r = c.get(f"/api/agent/runs/{run_id}", headers=HEADERS)
        assert r.status_code == 200
        assert r.json()["run"]["status"] == "interrupted"


def test_project_root_required_under_homebrew(settings, monkeypatch):
    monkeypatch.setattr(wiring, "ROOT", Path("/opt/homebrew/Cellar/localrag/0.1.0/libexec"))
    settings.agent.project_root = ""
    with pytest.raises(AppError) as info:
        wiring.project_workspace(settings)
    assert info.value.code == "WORKSPACE_INVALID"
