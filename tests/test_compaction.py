import json

from localrag import db
from localrag.llm.engine import is_looping
from tests.conftest import HEADERS


def _chat(client, message, chat_id=None):
    body = {"message": message}
    if chat_id:
        body["chat_id"] = chat_id
    with client.stream("POST", "/api/chat", json=body, headers=HEADERS) as resp:
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data:")]
    return json.loads(lines[0][5:])


def test_older_turns_are_summarised_and_only_last_exchange_kept(client, settings):
    first = _chat(client, "What is the refund policy?")
    cid = first["chat_id"]
    for q in ["And shipping?", "Any warranty?", "Gift cards?"]:
        _chat(client, q, chat_id=cid)
    conn = db.connect(settings.db_path)
    row = conn.execute("SELECT summary, summary_upto FROM chats WHERE id = ?", (cid,)).fetchone()
    assert row["summary"]
    assert row["summary_upto"] > 0
    # The prompt for the latest question carries the summary and exactly one earlier exchange.
    last_asst = conn.execute("SELECT id FROM messages WHERE chat_id = ? AND role='assistant' ORDER BY seq DESC LIMIT 1",
                             (cid,)).fetchone()[0]
    prompt = json.loads(conn.execute("SELECT prompt_json FROM messages WHERE id = ?", (last_asst,)).fetchone()[0])
    systems = [m for m in prompt if m["role"] == "system"]
    assert len(systems) == 2 and "Summary of the earlier conversation" in systems[1]["content"]
    user_turns = [m for m in prompt if m["role"] == "user"]
    assert len(user_turns) == 2  # one verbatim earlier question + the current one


def test_no_summary_for_a_short_chat(client, settings):
    first = _chat(client, "Hello there")
    _chat(client, "Second question", chat_id=first["chat_id"])
    conn = db.connect(settings.db_path)
    assert conn.execute("SELECT summary FROM chats WHERE id = ?", (first["chat_id"],)).fetchone()[0] is None


def test_loop_detector_catches_repeats_but_not_normal_text():
    looping = "The refund is thirty days. " * 6
    assert is_looping(looping)
    normal = ("Refunds are issued to the original payment method within five business days. "
              "Gift cards never expire and can be used at any store location.")
    assert not is_looping(normal)
