import threading
"""Real MLX training path: feedback -> dataset (real tokenizer) -> mlx_lm lora -> gate -> activation -> chat.
Runs only with RUN_MLX=1 (uses the cached base model). Thresholds are lowered so a few minutes is enough."""
import os
import time

import pytest

from localrag import db
from tests.test_training_flow import _seed

pytestmark = pytest.mark.skipif(os.environ.get("RUN_MLX") != "1", reason="set RUN_MLX=1 to run")


def test_train_activate_and_chat(tmp_path, monkeypatch, docs_dir):
    from fastapi.testclient import TestClient

    from localrag.api.app import create_app
    from localrag.config import Settings
    from localrag.llm.engine import MlxEngine
    from localrag.rag.embedder import HashEmbedder
    from localrag.train.manager import TrainManager

    monkeypatch.setattr(Settings, "db_path", property(lambda self: tmp_path / "app.db"))
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    s = Settings()
    s.feedback.min_style_corrections = 4
    s.feedback.min_user_examples = 8
    s.feedback.min_valid_examples = 2
    prof = s.training.profiles["3b"]
    prof.min_iters = 6
    prof.max_iters = 6
    db.migrate(s.db_path)
    conn = db.connect(s.db_path)
    _seed(conn, 8, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    _seed(conn, 8, kind="unknown", chat_prefix="u", correction=None, rating=1)

    mgr = TrainManager(s, threading.Lock())
    job_id, version = mgr.start()
    deadline = time.time() + 1500
    while mgr.running and time.time() < deadline:
        time.sleep(2)
    assert not mgr.running, "training did not finish in time"
    row = conn.execute("SELECT status, error, metrics_json FROM adapters WHERE version = ?", (version,)).fetchone()
    assert row["status"] in ("ready", "rejected"), (row["status"], row["error"])
    adir = tmp_path / "adapters" / version
    assert (adir / "adapters.safetensors").exists() and (adir / "train.jsonl").exists()
    import json as _json

    metrics = _json.loads(row["metrics_json"])
    assert metrics["trainable_tensors"] > 0
    assert metrics["best_iter"] in [h["iter"] for h in metrics["val_history"]]
    iters = [h["iter"] for h in metrics["val_history"]]
    assert iters[0] == 0 and len(iters) >= 2, iters
    print("METRICS", row["status"], metrics["gate"], metrics["base_val_loss"], metrics["best_val_loss"], iters, metrics.get("quality"), metrics.get("holdout"))

    engine = MlxEngine(s.model.id, s.model.cache_limit_gb)
    app = create_app(s, "t", engine=engine, embedder=HashEmbedder(384), load_model=False)
    h = {"X-LocalRAG-Token": "t"}
    with TestClient(app, base_url=f"http://127.0.0.1:{s.server.port}") as c:
        import asyncio
        asyncio.run(engine.load())
        r = c.post("/api/adapters/activate", json={"version": version}, headers=h)
        assert r.status_code == 200, r.text
        assert engine.state.adapter == version
        with c.stream("POST", "/api/chat", json={"message": "How long can I return an item?"}, headers=h) as resp:
            lines = [ln for ln in resp.iter_lines() if ln.startswith("event:")]
        assert "done" in [ln.split(":", 1)[1].strip() for ln in lines]
        from localrag import usage as _usage
        summary = _usage.summary(db.connect(s.db_path), 1, s.model.context_window)
        print("USAGE", summary["by_kind"], summary["chat"]["avg_prompt_tokens"])
        assert summary["by_kind"]["train"]["tokens_in"] > 0
        assert summary["by_kind"]["probe"]["tokens_in"] > 0 and summary["by_kind"]["probe"]["tokens_out"] > 0
        assert summary["by_kind"]["chat"]["tokens_in"] > 0 and summary["by_kind"]["chat"]["tokens_out"] > 0
        assert c.post("/api/adapters/activate", json={"version": None}, headers=h).status_code == 200
        assert engine.state.adapter is None
    engine.shutdown()


def test_cancel_mid_run_leaves_consistent_state(tmp_path, monkeypatch, docs_dir):
    """Cancel a real run part way: the adapter and job end 'cancelled', the heavy slot is released, and the
    engine still loads and answers with the base model afterwards."""
    import asyncio
    import threading as th

    from localrag import db as _db
    from localrag.config import Settings
    from localrag.llm.engine import MlxEngine
    from localrag.train.manager import TrainManager

    monkeypatch.setattr(Settings, "db_path", property(lambda self: tmp_path / "app.db"))
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    s = Settings()
    s.feedback.min_style_corrections = 4
    s.feedback.min_user_examples = 8
    s.feedback.min_valid_examples = 2
    prof = s.training.profiles["3b"]
    prof.min_iters = 400
    prof.max_iters = 400
    _db.migrate(s.db_path)
    conn = _db.connect(s.db_path)
    _seed(conn, 8, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    _seed(conn, 8, kind="unknown", chat_prefix="u", correction=None, rating=1)

    heavy = th.Lock()
    mgr = TrainManager(s, heavy)
    _, version = mgr.start()
    for _ in range(600):
        if mgr.state.get("iter") and mgr.state["iter"] >= 3:
            break
        time.sleep(1)
    assert mgr.cancel()
    deadline = time.time() + 120
    while mgr.running and time.time() < deadline:
        time.sleep(1)
    assert not mgr.running
    row = conn.execute("SELECT status FROM adapters WHERE version = ?", (version,)).fetchone()
    assert row["status"] == "cancelled"
    assert not heavy.locked()
    assert conn.execute("SELECT status FROM jobs WHERE kind='train' ORDER BY id DESC LIMIT 1").fetchone()[0] == "cancelled"

    engine = MlxEngine(s.model.id, s.model.cache_limit_gb)
    asyncio.run(engine.load())
    assert engine.state.state == "ready"
    engine.shutdown()
