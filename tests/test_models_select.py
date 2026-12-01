import pytest

from localrag.api import routes_models
from localrag import models
from tests.conftest import HEADERS


def test_model_list_excludes_embedding_models_and_marks_current(client):
    data = client.get("/api/models", headers=HEADERS).json()
    ids = [o["id"] for o in data["options"]]
    assert data["current"] == ids[0]
    assert not any("bge" in i for i in ids)


def test_select_validates_and_refuses_while_busy(client, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(routes_models, "LOCAL_FILE", tmp_path / "config.local.yaml")
    assert client.post("/api/models/select", json={"model_id": "not a model"}, headers=HEADERS).status_code == 400
    monkeypatch.setattr(routes_models, "_busy", lambda app: "training is running")
    r = client.post("/api/models/select", json={"model_id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit"}, headers=HEADERS)
    assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_RUNNING"


def test_select_saves_choice_and_clears_active_adapter(client, settings, monkeypatch, tmp_path):
    import yaml
    from localrag import db

    monkeypatch.setattr(routes_models, "LOCAL_FILE", tmp_path / "config.local.yaml")
    conn = db.connect(settings.db_path)
    conn.execute("INSERT INTO adapters(version, base_model, path, status, is_active, created_at) "
                 "VALUES ('v001', ?, '/x', 'ready', 1, 'now')", (settings.model.id,))
    target = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    r = client.post("/api/models/select", json={"model_id": target}, headers=HEADERS)
    assert r.status_code == 202 and r.json()["changed"] is True
    assert settings.model.id == target
    saved = yaml.safe_load((tmp_path / "config.local.yaml").read_text())
    assert saved["model"]["id"] == target
    assert conn.execute("SELECT COUNT(*) FROM adapters WHERE is_active = 1").fetchone()[0] == 0


def test_select_refused_while_agent_runs(client, settings, monkeypatch, tmp_path):
    import threading

    monkeypatch.setattr(routes_models, "LOCAL_FILE", tmp_path / "config.local.yaml")
    client.app.state.cancels["agent:x"] = threading.Event()
    try:
        r = client.post("/api/models/select", json={"model_id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit"},
                        headers=HEADERS)
        assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_RUNNING"
    finally:
        client.app.state.cancels.pop("agent:x", None)


def test_overlapping_allow_download_restores_offline(monkeypatch):
    import os

    import huggingface_hub.constants as hub

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hub, "HF_HUB_OFFLINE", True)
    a, b = models.allow_download(), models.allow_download()
    a.__enter__()
    b.__enter__()
    a.__exit__(None, None, None)
    assert os.environ["HF_HUB_OFFLINE"] == "0"  # b is still downloading
    b.__exit__(None, None, None)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert hub.HF_HUB_OFFLINE is True


def test_save_choice_is_atomic(monkeypatch, tmp_path):
    f = tmp_path / "config.local.yaml"
    original = "model:\n  id: old/model\n  context_window: 4096\nother: keep\n"
    f.write_text(original, encoding="utf-8")
    monkeypatch.setattr(routes_models, "LOCAL_FILE", f)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(routes_models.os, "replace", boom)
    with pytest.raises(OSError):
        routes_models._save_choice("new/model", 8192)
    assert f.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_failed_save_changes_nothing(client, settings, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from localrag import db

    monkeypatch.setattr(routes_models, "LOCAL_FILE", tmp_path / "config.local.yaml")

    def boom(model_id, context_window):
        raise OSError("disk full")

    monkeypatch.setattr(routes_models, "_save_choice", boom)
    conn = db.connect(settings.db_path)
    conn.execute("INSERT INTO adapters(version, base_model, path, status, is_active, created_at) "
                 "VALUES ('v001', ?, '/x', 'ready', 1, 'now')", (settings.model.id,))
    before = settings.model.id
    eng_before = client.app.state.engine.model_id
    tc = TestClient(client.app, base_url=str(client.base_url), raise_server_exceptions=False)
    r = tc.post("/api/models/select", json={"model_id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit"},
                headers=HEADERS)
    assert r.status_code == 500
    assert settings.model.id == before
    assert client.app.state.engine.model_id == eng_before
    assert conn.execute("SELECT is_active FROM adapters WHERE version = 'v001'").fetchone()[0] == 1
