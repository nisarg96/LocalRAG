import json
import time

from localrag import db
from localrag.api.app import create_app
from localrag.llm.engine import FakeEngine
from localrag.rag.embedder import HashEmbedder
from fastapi.testclient import TestClient
from tests.conftest import HEADERS, TOKEN

LONG = " ".join(f"word{i}" for i in range(400))


def _slow_client(settings, engine=None):
    engine = engine or FakeEngine(reply=LONG, token_delay=0.02)
    app = create_app(settings, TOKEN, engine=engine, embedder=HashEmbedder(384), load_model=False)
    return TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}")


def _assistant_row(settings, chat_id):
    return db.connect(settings.db_path).execute(
        "SELECT status, content, gen_json FROM messages WHERE chat_id=? AND role='assistant'", (chat_id,)
    ).fetchone()


def test_cancel_endpoint_stops_stream(settings):
    with _slow_client(settings) as c:
        with c.stream("POST", "/api/chat", json={"message": "tell me"}, headers=HEADERS) as resp:
            lines = resp.iter_lines()
            meta = None
            for line in lines:
                if line.startswith("data:"):
                    meta = json.loads(line[5:])
                    break
            msg_id = meta["assistant_message_id"]
            r = c.post(f"/api/chat/{msg_id}/cancel", headers=HEADERS)
            assert r.status_code == 204
            rest = [ln for ln in lines if ln.startswith("event:")]
        assert "done" in [ln.split(":", 1)[1].strip() for ln in rest]
        row = _assistant_row(settings, meta["chat_id"])
        assert row["status"] == "cancelled"
        assert json.loads(row["gen_json"])["finish_reason"] == "cancelled"
        assert 0 < len(row["content"]) < len(LONG)


def test_client_disconnect_cancels_generation(settings):
    engine = FakeEngine(reply=LONG, token_delay=0.02)
    with _slow_client(settings, engine) as c:
        chat_id = None
        with c.stream("POST", "/api/chat", json={"message": "tell me"}, headers=HEADERS) as resp:
            lines = resp.iter_lines()
            for line in lines:
                if line.startswith("data:"):
                    chat_id = json.loads(line[5:])["chat_id"]
                    break
            # read a few tokens, then drop the connection
            seen = 0
            for line in lines:
                if line.startswith("event: token"):
                    seen += 1
                if seen >= 5:
                    break
        assert chat_id
        for _ in range(100):
            row = _assistant_row(settings, chat_id)
            if row["status"] != "streaming":
                break
            time.sleep(0.05)
        assert row["status"] == "cancelled", dict(row)
        assert len(row["content"]) < len(LONG)
        # The engine must stop producing tokens, not just the database row changing.
        time.sleep(0.3)
        frozen = engine.emitted
        time.sleep(0.5)
        assert engine.emitted == frozen, "generation kept running after disconnect"
