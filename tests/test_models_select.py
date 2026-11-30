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
