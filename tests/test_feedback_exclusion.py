import json

from localrag import corrections, db
from localrag.rag.embedder import HashEmbedder

HEADERS = {"X-LocalRAG-Token": "test-token"}
QUESTION = "What is the code?"
CORRECTION = "The code is forty two for the answer to everything"


def _doc_exists(settings, fid: int) -> bool:
    conn = db.connect(settings.db_path)
    return conn.execute("SELECT 1 FROM documents WHERE uri = ?", (corrections.uri_for(fid),)).fetchone() is not None


def test_excluding_knowledge_correction_removes_it_from_index(settings, client):
    conn = db.connect(settings.db_path)
    prompt = json.dumps([{"role": "user", "content": f"SOURCES:\n[1] x\n\nQUESTION: {QUESTION}"}])
    conn.execute(
        "INSERT INTO feedback(id, rating, correction, prompt_json, answer, kind, created_at, updated_at) "
        "VALUES (7, -1, ?, ?, 'old', 'knowledge', 'now', 'now')",
        (CORRECTION, prompt),
    )
    corrections.write(settings, 7, QUESTION, CORRECTION, HashEmbedder(384))
    assert _doc_exists(settings, 7)

    r = client.patch("/api/feedback/7", json={"excluded": True}, headers=HEADERS)
    assert r.status_code == 200, r.text
    assert not _doc_exists(settings, 7)

    r = client.patch("/api/feedback/7", json={"excluded": False}, headers=HEADERS)
    assert r.status_code == 200, r.text
    assert _doc_exists(settings, 7)
