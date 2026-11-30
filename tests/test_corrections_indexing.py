import json

from localrag import corrections, db
from localrag.rag.embedder import HashEmbedder


def _knowledge_feedback(settings, fid: int) -> None:
    conn = db.connect(settings.db_path)
    prompt = json.dumps([{"role": "user", "content": "SOURCES:\n[1] x\n\nQUESTION: What is the code?"}])
    conn.execute(
        "INSERT INTO feedback(id, rating, correction, prompt_json, answer, kind, created_at, updated_at) "
        "VALUES (?, -1, ?, ?, 'old', 'knowledge', 'now', 'now')",
        (fid, "The code is forty two for the answer to everything", prompt),
    )


def test_knowledge_correction_is_indexed_not_skipped(settings):
    _knowledge_feedback(settings, 7)
    corrections.sync(settings, HashEmbedder(384))
    conn = db.connect(settings.db_path)
    row = conn.execute("SELECT status, reason, chunk_count FROM documents WHERE uri = ?",
                       (corrections.uri_for(7),)).fetchone()
    assert row is not None
    assert row["status"] == "indexed", dict(row)
    assert row["chunk_count"] > 0


def test_write_path_also_indexes(settings):
    conn = db.connect(settings.db_path)
    corrections.write(settings, 9, "What is the code?", "The code is forty two for the answer to everything",
                      HashEmbedder(384))
    row = conn.execute("SELECT status FROM documents WHERE uri = ?", (corrections.uri_for(9),)).fetchone()
    assert row["status"] == "indexed"
