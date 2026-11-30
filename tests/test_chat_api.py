import json
import time

from tests.conftest import HEADERS


def _wait_job(client, job_id, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}", headers=HEADERS).json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def _events(resp):
    out = []
    event = None
    for line in resp.iter_lines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            out.append((event, json.loads(line.split(":", 1)[1].strip())))
    return out


def test_add_source_index_and_chat(client, docs_dir):
    (docs_dir / "policy.md").write_text("Refund policy: returns accepted within 30 days.", encoding="utf-8")
    r = client.post("/api/sources", json={"path": str(docs_dir)}, headers=HEADERS)
    assert r.status_code == 201, r.text
    job = _wait_job(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job

    with client.stream("POST", "/api/chat", json={"message": "What is the refund policy?"},
                       headers=HEADERS) as resp:
        assert resp.status_code == 200
        events = _events(resp)

    names = [e for e, _ in events]
    assert names[0] == "meta" and names[-1] == "done"
    meta = events[0][1]
    assert meta["sources"] and meta["sources"][0]["label"].startswith("policy.md")
    text = "".join(d["t"] for e, d in events if e == "token")
    assert text.strip()

    chat = client.get(f"/api/chats/{meta['chat_id']}", headers=HEADERS).json()
    roles = [m["role"] for m in chat["messages"]]
    assert roles == ["user", "assistant"]
    assert chat["messages"][1]["status"] == "complete"
    assert chat["messages"][1]["sources"][0]["n"] == 1


def test_prompt_snapshot_stored(client, docs_dir, settings):
    from localrag import db

    (docs_dir / "a.txt").write_text("Shipping takes five days.", encoding="utf-8")
    r = client.post("/api/sources", json={"path": str(docs_dir)}, headers=HEADERS)
    _wait_job(client, r.json()["job_id"])
    with client.stream("POST", "/api/chat", json={"message": "How long is shipping?"}, headers=HEADERS) as resp:
        events = _events(resp)
    asst_id = events[0][1]["assistant_message_id"]
    row = db.connect(settings.db_path).execute(
        "SELECT prompt_json FROM messages WHERE id=?", (asst_id,)).fetchone()
    messages = json.loads(row["prompt_json"])
    assert messages[0]["role"] == "system"
    assert "Shipping takes five days" in messages[-1]["content"]


def test_bad_path_rejected(client):
    r = client.post("/api/sources", json={"path": "/definitely/not/here"}, headers=HEADERS)
    assert r.status_code == 400 and r.json()["error"]["code"] == "BAD_PATH"


def test_data_dir_refused_as_source(client, settings):
    r = client.post("/api/sources", json={"path": str(settings.data_dir)}, headers=HEADERS)
    assert r.status_code == 400


def test_chat_unknown_chat_id_404(client):
    r = client.post("/api/chat", json={"chat_id": "nope", "message": "hi"}, headers=HEADERS)
    assert r.status_code == 404


def test_chat_requires_token(client):
    r = client.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 403
