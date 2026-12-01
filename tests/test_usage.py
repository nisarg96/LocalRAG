import json

from localrag import db, usage
from localrag.config import Settings
from tests.conftest import HEADERS
from tests.test_training_flow import _seed


def test_chat_answer_records_usage_and_tokens(client, settings):
    client.post("/api/sources", json={"path": "/tmp", "index_now": False}, headers=HEADERS)
    with client.stream("POST", "/api/chat", json={"message": "How long is shipping?"}, headers=HEADERS) as resp:
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data:")]
    meta = json.loads(lines[0][5:])
    conn = db.connect(settings.db_path)
    row = conn.execute("SELECT kind, ref, tokens_in, tokens_out, status FROM usage_events WHERE kind='chat'").fetchone()
    assert row["ref"] == meta["assistant_message_id"]
    assert row["tokens_in"] > 0 and row["tokens_out"] > 0 and row["status"] == "complete"
    msg = conn.execute("SELECT tokens_in, tokens_out FROM messages WHERE id = ?", (row["ref"],)).fetchone()
    assert msg["tokens_in"] == row["tokens_in"]


def test_usage_summary_totals_kinds_and_context(client, settings):
    conn = db.connect(settings.db_path)
    usage.record(conn, kind="chat", ref="m1", model_id="m", adapter=None, tokens_in=1000, tokens_out=100,
                 duration_ms=2000, gen_tps=40.0, status="complete")
    usage.record(conn, kind="chat", ref="m2", model_id="m", adapter=None, tokens_in=3000, tokens_out=50,
                 duration_ms=4000, gen_tps=30.0, status="cancelled")
    usage.record(conn, kind="train", ref="v001", model_id="m", adapter="v001", tokens_in=50000, tokens_out=0,
                 gen_tps=900.0, status="ready")
    usage.record(conn, kind="probe", ref="probe:v001", model_id="m", adapter=None, tokens_in=400, tokens_out=300,
                 status="done")
    data = client.get("/api/usage?days=7", headers=HEADERS).json()
    assert data["totals"]["calls"] == 4
    assert data["totals"]["tokens_total"] == 1000 + 100 + 3000 + 50 + 50000 + 400 + 300
    assert data["by_kind"]["chat"]["calls"] == 2 and data["by_kind"]["train"]["tokens_in"] == 50000
    assert data["chat"]["answers"] == 2 and data["chat"]["cancelled"] == 1
    assert data["chat"]["max_context_used_pct"] == round(100 * 3000 / 32768, 1)
    assert data["training"][0]["version"] == "v001"
    assert data["by_day"] and data["by_day"][0]["calls"] == 4


def test_usage_rejects_unknown_kind(settings):
    import pytest

    conn = db.connect(settings.db_path)
    with pytest.raises(ValueError):
        usage.record(conn, kind="bogus", ref=None, model_id=None, adapter=None, tokens_in=0, tokens_out=0)


def test_usage_window_excludes_rows_older_than_cutoff_on_boundary_day(settings):
    from datetime import UTC, datetime, timedelta

    db.migrate(settings.db_path)
    conn = db.connect(settings.db_path)
    conn.execute("DELETE FROM usage_events")
    old = (datetime.now(UTC) - timedelta(days=7, minutes=1)).isoformat(timespec="seconds")
    conn.execute("INSERT INTO usage_events(created_at, kind, tokens_in, tokens_out) VALUES (?, 'chat', 5, 5)", (old,))
    usage.record(conn, kind="chat", ref=None, model_id="m", adapter=None, tokens_in=1, tokens_out=1)
    out = usage.summary(conn, 7, 32768)
    assert out["totals"]["calls"] == 1
