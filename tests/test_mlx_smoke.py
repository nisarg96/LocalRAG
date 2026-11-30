"""Real MLX smoke test. Runs only with RUN_MLX=1 (downloads the model on first run)."""
import asyncio
import os
import threading

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_MLX") != "1", reason="set RUN_MLX=1 to run")


def test_load_and_generate():
    from localrag.config import load_settings
    from localrag.llm.engine import MlxEngine

    s = load_settings()

    async def run():
        eng = MlxEngine(s.model.id, s.model.cache_limit_gb)
        await eng.load()
        assert eng.state.state == "ready"
        cancel = threading.Event()
        q, done = await eng.generate([{"role": "user", "content": "Say hello in one word."}], max_tokens=8, temperature=0.0,
                                     top_p=1.0, cancel=cancel)
        parts = []
        while (tok := await q.get()) is not None:
            parts.append(tok)
        result = await done
        assert result["finish_reason"] in ("stop", "length")
        assert "".join(parts).strip()
        await eng.unload()
        assert eng.state.state == "unloaded"
        eng.shutdown()

    asyncio.run(run())


def test_end_to_end_chat_real_model(tmp_path, monkeypatch):
    """Real MLX model + real fastembed embedder through the HTTP API (index, then streamed chat)."""
    import json
    import time

    from fastapi.testclient import TestClient

    from localrag import db
    from localrag.api.app import create_app
    from localrag.config import Settings
    from localrag.llm.engine import MlxEngine
    from localrag.rag.embedder import make_embedder

    monkeypatch.setattr(Settings, "db_path", property(lambda self: tmp_path / "app.db"))
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    s = Settings()
    docs = tmp_path.parent / (tmp_path.name + "_docs")
    docs.mkdir()
    (docs / "policy.md").write_text("Our refund policy allows returns within 30 days of purchase.")
    token = "t"
    h = {"X-LocalRAG-Token": token}
    engine = MlxEngine(s.model.id, s.model.cache_limit_gb)
    app = create_app(s, token, engine=engine, embedder=make_embedder(s.embedding), load_model=True)
    with TestClient(app, base_url=f"http://127.0.0.1:{s.server.port}") as c:
        for _ in range(300):
            if c.get("/api/health", headers=h).json()["model"]["state"] == "ready":
                break
            time.sleep(0.2)
        r = c.post("/api/sources", json={"path": str(docs)}, headers=h)
        jid = r.json()["job_id"]
        for _ in range(300):
            job = c.get(f"/api/jobs/{jid}", headers=h).json()
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.2)
        assert job["status"] == "succeeded", job
        with c.stream("POST", "/api/chat", json={"message": "How many days can I return an item?"}, headers=h) as resp:
            lines = [ln for ln in resp.iter_lines() if ln.startswith("data:")]
        text = "".join(json.loads(ln[5:])["t"] for ln in lines if '"t"' in ln)
        assert text.strip()
        assert "30" in text or "days" in text.lower(), text
