from localrag import db
from tests.conftest import HEADERS


def _chat(settings, chat_id, title, messages):
    conn = db.connect(settings.db_path)
    conn.execute("INSERT INTO chats(id, title, created_at, updated_at) VALUES (?, ?, 'now', 'now')", (chat_id, title))
    for seq, (role, content) in enumerate(messages, 1):
        conn.execute(
            "INSERT INTO messages(id, chat_id, seq, role, content, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'complete', 'now')",
            (f"{chat_id}-{seq}", chat_id, seq, role, content),
        )


def _ids(client, q):
    r = client.get("/api/chats/search", params={"q": q}, headers=HEADERS)
    assert r.status_code == 200, r.text
    return {c["id"] for c in r.json()}


def test_search_matches_titles_and_message_text(client, settings):
    _chat(settings, "c1", "Refund questions", [("user", "how long for returns")])
    _chat(settings, "c2", "Shipping", [("user", "express delivery rate"), ("assistant", "Refunds take 5 days")])
    _chat(settings, "c3", "Unrelated", [("user", "office plants")])
    assert _ids(client, "refund") == {"c1", "c2"}
    assert _ids(client, "PLANTS") == {"c3"}


def test_empty_query_lists_all_chats(client, settings):
    _chat(settings, "c1", "One", [])
    _chat(settings, "c2", "Two", [])
    assert _ids(client, "") == {"c1", "c2"}


def test_wildcards_are_literal(client, settings):
    _chat(settings, "c1", "Discount 50% off", [("user", "snake_case names")])
    _chat(settings, "c2", "Discount 500 off", [("user", "snakeXcase names")])
    assert _ids(client, "50%") == {"c1"}
    assert _ids(client, "snake_case") == {"c1"}
