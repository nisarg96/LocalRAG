"""Knowledge corrections: the feedback table is the source of truth; retrieval documents are derived from it.

A knowledge correction (new facts the sources lack) becomes a document in the built-in source
'localrag://user-corrections' so retrieval can find it. The document is rewritten on each change and
synced idempotently, so an embedding-model reindex can rebuild it from the feedback table.
"""
from __future__ import annotations

from localrag import db
from localrag.config import Settings
from localrag.ingest.pipeline import delete_text_document, write_text_document
from localrag.util import now_iso

BUILTIN_PATH = "localrag://user-corrections"
URI_PREFIX = "localrag://correction/"


def is_builtin_path(path: str) -> bool:
    return path.startswith("localrag://")


def ensure_source(conn) -> int:
    row = conn.execute("SELECT id FROM sources WHERE path = ?", (BUILTIN_PATH,)).fetchone()
    if row:
        return row["id"]
    return conn.execute(
        "INSERT INTO sources(path, kind, state, created_at) VALUES (?, 'dir', 'ready', ?)",
        (BUILTIN_PATH, now_iso()),
    ).lastrowid


def uri_for(feedback_id: int) -> str:
    return f"{URI_PREFIX}{feedback_id}"


def document_text(question: str, correction: str) -> str:
    return f"Question: {question}\nCorrected answer: {correction}"


def write(settings: Settings, feedback_id: int, question: str, correction: str, embedder) -> None:
    conn = db.connect(settings.db_path)
    sid = ensure_source(conn)
    write_text_document(settings, sid, uri_for(feedback_id), f"User correction #{feedback_id}.txt",
                        document_text(question, correction), embedder)


def remove(conn, feedback_id: int) -> None:
    delete_text_document(conn, uri_for(feedback_id))


def sync(settings: Settings, embedder) -> dict:
    """Make the corrections documents match the feedback table: write knowledge corrections, drop the rest."""
    from localrag.feedback import question_from_prompt

    conn = db.connect(settings.db_path)
    sid = ensure_source(conn)
    rows = conn.execute(
        "SELECT id, prompt_json, correction FROM feedback WHERE kind='knowledge' AND excluded=0 "
        "AND correction IS NOT NULL").fetchall()
    wanted = {uri_for(r["id"]) for r in rows}
    for r in rows:
        write_text_document(settings, sid, uri_for(r["id"]), f"User correction #{r['id']}.txt",
                            document_text(question_from_prompt(r["prompt_json"]), r["correction"]), embedder)
    stale = [r["uri"] for r in conn.execute(
        "SELECT uri FROM documents WHERE source_id = ? AND uri LIKE ?", (sid, URI_PREFIX + "%")).fetchall()
        if r["uri"] not in wanted]
    for uri in stale:
        delete_text_document(conn, uri)
    return {"status": "ready", "written": len(rows), "removed": len(stale), "pruned": len(stale)}
