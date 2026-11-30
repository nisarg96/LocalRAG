import asyncio

from localrag import db
from localrag.llm import compact


class _FailingEngine:
    class state:  # noqa: N801 - mirrors engine.state.adapter
        adapter = None

    async def generate(self, *args, **kwargs):
        raise RuntimeError("engine down")


def test_failed_summary_keeps_previous_summary(settings):
    conn = db.connect(settings.db_path)
    conn.execute(
        "INSERT INTO chats(id, title, created_at, updated_at, summary, summary_upto) "
        "VALUES ('c1', 't', 'now', 'now', 'old summary', 2)"
    )
    rows = [
        (1, "user", "q1", "complete"), (2, "assistant", "a1", "complete"),
        (3, "user", "q2", "complete"), (4, "assistant", "a2", "complete"),
        (5, "user", "q3", "complete"), (6, "assistant", "a3", "complete"),
    ]
    for seq, role, content, status in rows:
        conn.execute(
            "INSERT INTO messages(id, chat_id, seq, role, content, status, created_at) "
            "VALUES (?, 'c1', ?, ?, ?, ?, 'now')",
            (f"m{seq}", seq, role, content, status),
        )
    # Exchange 2 (assistant seq 4) is newer than summary_upto=2, so a summary is attempted and fails.
    result = asyncio.run(compact.refresh_summary(_FailingEngine(), conn, settings, "c1"))
    assert result == "old summary"
