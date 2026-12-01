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


def test_correction_is_reembedded_after_embedding_model_change(settings, docs_dir, job_id):
    from localrag.ingest.pipeline import PIPELINE_VERSION, index_source

    (docs_dir / "policy.md").write_text("Returns are accepted within 30 days of purchase.", encoding="utf-8")
    conn = db.connect(settings.db_path)
    sid = conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                       (str(docs_dir.resolve()),)).lastrowid
    index_source(settings, sid, HashEmbedder(384), job_id)
    _knowledge_feedback(settings, 11)
    corrections.sync(settings, HashEmbedder(384))

    settings.embedding.id = "another/embedder"
    job2 = conn.execute("INSERT INTO jobs(kind, status, created_at) VALUES ('index', 'running', 'now')").lastrowid
    index_source(settings, sid, HashEmbedder(384), job2)

    row = conn.execute("SELECT pipeline_version FROM documents WHERE uri = ?",
                       (corrections.uri_for(11),)).fetchone()
    assert row["pipeline_version"] == PIPELINE_VERSION
