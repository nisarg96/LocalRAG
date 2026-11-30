"""Feedback on assistant answers: thumbs up/down, optional correction, grounding classification."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from localrag import db
from localrag.errors import AppError
from localrag import corrections
from localrag.feedback import classify, grounding_score, question_from_prompt, split_prompt
from localrag.util import now_iso

router = APIRouter()

class FeedbackIn(BaseModel):
    rating: int = Field(description="1 = thumbs up, -1 = thumbs down")
    correction: str | None = Field(default=None, max_length=8000)


class FeedbackPatch(BaseModel):
    excluded: bool


def _feedback_dict(row) -> dict[str, Any]:
    return {
        "id": row["id"], "message_id": row["message_id"], "chat_id": row["chat_id"],
        "rating": row["rating"], "correction": row["correction"],
        "grounded_score": row["grounded_score"], "kind": row["kind"], "excluded": bool(row["excluded"]),
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


def _pool(conn) -> dict[str, Any]:
    s = conn.execute(
        "SELECT SUM(CASE WHEN correction IS NOT NULL AND kind='style' AND excluded=0 THEN 1 ELSE 0 END) AS style, "
        "SUM(CASE WHEN correction IS NULL AND rating=1 AND excluded=0 THEN 1 ELSE 0 END) AS up, "
        "SUM(CASE WHEN correction IS NOT NULL AND kind='knowledge' AND excluded=0 THEN 1 ELSE 0 END) AS knowledge "
        "FROM feedback"
    ).fetchone()
    return {"style_corrections": s["style"] or 0, "thumbs_up": s["up"] or 0, "knowledge_corrections": s["knowledge"] or 0}


@router.put("/messages/{message_id}/feedback")
async def put_feedback(message_id: str, body: FeedbackIn, request: Request) -> dict[str, Any]:
    app = request.app
    s = app.state.settings
    conn = db.connect(s.db_path)
    if body.rating not in (1, -1):
        raise AppError("VALIDATION", 400, "rating must be 1 or -1")
    msg = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
    if msg is None:
        raise AppError("NOT_FOUND", 404, "message not found")
    if msg["role"] != "assistant" or msg["status"] != "complete" or not msg["prompt_json"]:
        raise AppError("VALIDATION", 400, "feedback applies to completed answers only")

    correction = (body.correction or "").strip() or None
    score = kind = None
    if correction:
        sources, question = split_prompt(json.loads(msg["prompt_json"]))
        score = grounding_score(correction, sources, question)
        kind = classify(score, s.feedback.grounding_threshold)
    else:
        kind = "unknown"

    now = now_iso()
    existing = conn.execute("SELECT * FROM feedback WHERE message_id = ?", (message_id,)).fetchone()
    conn.execute("BEGIN IMMEDIATE")
    try:
        if existing:
            fb_id = existing["id"]
            conn.execute(
                "UPDATE feedback SET rating=?, correction=?, grounded_score=?, kind=?, excluded=0, updated_at=? "
                "WHERE id=?", (body.rating, correction, score, kind, now, fb_id))
        else:
            cur = conn.execute(
                "INSERT INTO feedback(message_id, chat_id, rating, correction, prompt_json, answer, "
                "grounded_score, kind, excluded, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,0,?,?)",
                (message_id, msg["chat_id"], body.rating, correction, msg["prompt_json"], msg["content"],
                 score, kind, now, now))
            fb_id = cur.lastrowid
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    # Knowledge corrections are retrieval documents, never training data.
    if kind == "knowledge":
        question = split_prompt(json.loads(msg["prompt_json"]))[1]
        await asyncio.to_thread(corrections.write, s, fb_id, question, correction, app.state.embedder)
    else:
        corrections.remove(conn, fb_id)

    row = conn.execute("SELECT * FROM feedback WHERE id = ?", (fb_id,)).fetchone()
    return {"feedback": _feedback_dict(row), "pool": _pool(conn)}


@router.delete("/messages/{message_id}/feedback", status_code=204)
def delete_feedback(message_id: str, request: Request) -> Response:
    conn = db.connect(request.app.state.settings.db_path)
    row = conn.execute("SELECT id FROM feedback WHERE message_id = ?", (message_id,)).fetchone()
    if row is None:
        raise AppError("NOT_FOUND", 404, "no feedback for this message")
    corrections.remove(conn, row["id"])
    conn.execute("DELETE FROM feedback WHERE id = ?", (row["id"],))
    return Response(status_code=204)


@router.get("/feedback")
def list_feedback(request: Request, rating: int | None = None, kind: str | None = None,
                  excluded: bool | None = None) -> dict[str, Any]:
    conn = db.connect(request.app.state.settings.db_path)
    sql, args = "SELECT * FROM feedback WHERE 1=1", []
    if rating is not None:
        sql += " AND rating = ?"; args.append(rating)
    if kind is not None:
        sql += " AND kind = ?"; args.append(kind)
    if excluded is not None:
        sql += " AND excluded = ?"; args.append(int(excluded))
    sql += " ORDER BY id DESC LIMIT 500"
    rows = conn.execute(sql, args).fetchall()
    return {"items": [_feedback_dict(r) for r in rows], "pool": _pool(conn)}


@router.patch("/feedback/{feedback_id}")
async def patch_feedback(feedback_id: int, body: FeedbackPatch, request: Request) -> dict[str, Any]:
    app = request.app
    s = app.state.settings
    conn = db.connect(s.db_path)
    row = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
    if row is None:
        raise AppError("NOT_FOUND", 404, "feedback not found")
    conn.execute("UPDATE feedback SET excluded = ?, updated_at = ? WHERE id = ?",
                 (int(body.excluded), now_iso(), feedback_id))
    # An excluded knowledge correction must leave the retrieval index now, not at the next sync.
    if row["kind"] == "knowledge" and row["correction"] is not None:
        if body.excluded:
            corrections.remove(conn, feedback_id)
        else:
            question = question_from_prompt(row["prompt_json"])
            await asyncio.to_thread(corrections.write, s, feedback_id, question, row["correction"], app.state.embedder)
    row = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
    return {"feedback": _feedback_dict(row), "pool": _pool(conn)}


@router.get("/corrections")
def list_corrections(request: Request) -> dict[str, Any]:
    """Read-only view of the built-in 'User corrections' source: knowledge corrections that are indexed for
    retrieval. Excluded rows are listed with excluded=true and are not searchable."""
    conn = db.connect(request.app.state.settings.db_path)
    rows = conn.execute(
        "SELECT id, prompt_json, correction, excluded, created_at FROM feedback "
        "WHERE kind = 'knowledge' AND correction IS NOT NULL ORDER BY id DESC LIMIT 200").fetchall()
    items = [{"feedback_id": r["id"], "question": question_from_prompt(r["prompt_json"]), "correction": r["correction"],
              "excluded": bool(r["excluded"]), "created_at": r["created_at"]} for r in rows]
    active = sum(1 for i in items if not i["excluded"])
    return {"source": "User corrections", "read_only": True, "count": active, "items": items}
