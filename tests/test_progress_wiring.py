import os
import subprocess
import sys
from pathlib import Path

from localrag import model_loader
from localrag.api import app as app_module
from localrag.models_progress import STATES
from tests.conftest import HEADERS

REPO = Path(__file__).resolve().parent.parent


def test_app_serves_progress(client):
    r = client.get("/api/models/progress", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["state"] in STATES

    r = client.get("/api/models/progress")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "BAD_TOKEN"


def test_index_has_progress_hooks(client):
    html = client.get("/").text
    assert 'id="download-progress"' in html
    assert "/static/js/download-progress.js" in html
    assert "/static/css/progress.css" in html
    assert '<meta name="description"' in html
    assert "og:title" in html
    # The progress section sits outside the chat panel, so it is never hidden behind it.
    assert html.index('id="download-progress"') < html.index('id="panel-chat"')


def test_data_dir_env_override(tmp_path):
    env = dict(os.environ, LOCALRAG_DATA_DIR=str(tmp_path))
    out = subprocess.run(
        [sys.executable, "-c", "from localrag.config import DATA_DIR; print(DATA_DIR)"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60, check=True,
    )
    assert out.stdout.strip() == str(tmp_path)


async def test_startup_load_uses_progress(client, monkeypatch):
    calls: list[object] = []

    async def recorder(app, *args, **kwargs):
        calls.append(app)

    monkeypatch.setattr(model_loader, "load_with_progress", recorder)
    await app_module._load_model(client.app)
    assert len(calls) == 1
