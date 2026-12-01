"""Chat (SSE streaming), chat history, cancel."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from localrag import db
from localrag.errors import AppError
from localrag.llm.compact import KEEP_VERBATIM_EXCHANGES, refresh_summary
from localrag.llm.prompts import build_messages, pack_sources
from localrag.rag.retriever import Hit, search
from localrag import usage
from localrag.util import new_id, now_iso
from localrag.web import flow as web_flow

router = APIRouter()


class ChatOptions(BaseModel):
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_ids: list[int] | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=16, le=4096)
    # None: automatic (intent check). True: search the web for this message. False: never for this message.
    web: bool | None = None
    # The user's answer to a web_permission event, sent with the re-sent message.
    web_decision: Literal["once", "session", "always", "deny"] | None = None


class ChatIn(BaseModel):
    chat_id: str | None = None
    message: str = Field(min_length=1, max_length=8000)
    options: ChatOptions = Field(default_factory=ChatOptions)


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, ensure_ascii=False)}


def _source_dict(n: int, hit: Hit) -> dict[str, Any]:
    return {
        "n": n, "chunk_id": hit.chunk_id, "doc_id": hit.doc_id, "path": hit.uri,
        "label": hit.label, "snippet": hit.text[:240], "score": hit.score,
    }


def _last_seq(conn, chat_id: str) -> int:
    """Read right before inserting, with no await in between: another turn in this chat may have finished
    while the request awaited (web search, summary), and a stale seq would break UNIQUE(chat_id, seq)."""
    return conn.execute("SELECT COALESCE(MAX(seq), 0) FROM messages WHERE chat_id = ?", (chat_id,)).fetchone()[0]


def _fixed_reply(conn, chat_id: str, message: str, text: str, gen: dict[str, Any],
                 model_id: str, web: dict[str, Any] | None) -> EventSourceResponse:
    """Store and stream a reply that does not come from the model (no generation, no usage record)."""
    now = now_iso()
    seq = _last_seq(conn, chat_id)
    user_id, asst_id = new_id(), new_id()
    conn.execute("INSERT INTO messages(id, chat_id, seq, role, content, status, created_at) "
                 "VALUES (?, ?, ?, 'user', ?, 'complete', ?)", (user_id, chat_id, seq + 1, message, now))
    conn.execute("INSERT INTO messages(id, chat_id, seq, role, content, status, model_id, tokens_out, latency_ms, "
                 "gen_json, sources_json, created_at) VALUES (?, ?, ?, 'assistant', ?, 'complete', ?, 0, 0, ?, '[]', ?)",
                 (asst_id, chat_id, seq + 2, text, model_id, json.dumps(gen), now))
    conn.execute("UPDATE chats SET updated_at=? WHERE id=?", (now, chat_id))

    async def stream():
        yield _sse("meta", {"chat_id": chat_id, "user_message_id": user_id, "assistant_message_id": asst_id,
                            "adapter_version": None, "sources": [], "web": web})
        yield _sse("token", {"t": text})
        yield _sse("done", {"finish_reason": gen["finish_reason"], "tokens_out": 0, "latency_ms": 0})

    return EventSourceResponse(stream())


def _history(conn, chat_id: str, turns: int) -> list[dict[str, str]]:
    """Recent user/assistant pairs. A user message is kept only when its reply completed,
    so a cancelled or failed turn does not leave an unpaired question in the prompt."""
    rows = conn.execute(
        "SELECT role, content, status FROM messages WHERE chat_id = ? ORDER BY seq", (chat_id,)
    ).fetchall()
    pairs: list[dict[str, str]] = []
    for i, row in enumerate(rows[:-1]):
        nxt = rows[i + 1]
        if row["role"] == "user" and nxt["role"] == "assistant" and nxt["status"] == "complete":
            pairs.append({"role": "user", "content": row["content"]})
            pairs.append({"role": "assistant", "content": nxt["content"]})
    return pairs[-turns * 2:] if turns > 0 else []


def _retrieve(settings, embedder, query: str, top_k: int, source_ids: list[int] | None) -> list[Hit]:
    import numpy as np

    conn = db.connect(settings.db_path)
    qvec = embedder.embed_query(query)
    if not np.any(qvec):
        qvec = None
    return search(
        conn, qvec, query,
        top_k=top_k, candidate_k=settings.retrieval.candidate_k,
        rrf_k=settings.retrieval.rrf_k, source_ids=source_ids,
    )


@router.post("/chat")
async def chat(body: ChatIn, request: Request) -> EventSourceResponse:
    app = request.app
    s = app.state.settings
    engine = app.state.engine
    if app.state.train.running:
        raise AppError("CHAT_PAUSED_TRAINING", 423, "chat is paused while an adapter trains")
    if engine is None or engine.state.state != "ready":
        state = engine.state.state if engine else "unloaded"
        raise AppError("MODEL_NOT_READY", 503, f"model state: {state}")

    conn = db.connect(s.db_path)
    now = now_iso()
    chat_id = body.chat_id
    chat_id_existed = bool(chat_id)
    if chat_id and not conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone():
        raise AppError("NOT_FOUND", 404, "chat not found")

    # Web lookup is decided before anything is written: a permission request must leave no chat rows.
    web = web_flow.plan(conn, app.state, chat_id, body.message, body.options.web, body.options.web_decision)
    if web.action == "ask":
        async def ask():
            yield _sse("web_permission", {"query": web.query, "reason": web.reason})
        return EventSourceResponse(ask())

    if not chat_id:
        chat_id = new_id()
        conn.execute("INSERT INTO chats(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                     (chat_id, body.message[:60], now, now))

    web_meta, web_hits = web.meta(), []
    if web.action == "clarify":
        return _fixed_reply(conn, chat_id, body.message, web_flow.CLARIFY_TEXT,
                            {"finish_reason": web_flow.CLARIFY_FINISH, "time_hint": web.time_hint}, s.model.id,
                            web_meta)
    if web.action == "search":
        outcome = await web_flow.run_search(conn, chat_id, web, app.state.web_client_factory)
        web_meta = {"status": outcome.status, "query": web.query, "result_count": len(outcome.results)}
        if not outcome.results:  # say so; never let the model answer a live question without the results
            return _fixed_reply(conn, chat_id, body.message, web_flow.failure_text(web.query, outcome),
                                {"finish_reason": "web_" + outcome.status}, s.model.id, web_meta)
        web_hits = [web_flow.WebHit(r) for r in outcome.results]

    # Older turns are compacted into a summary; only the last exchange stays verbatim (see llm/compact.py).
    summary = await refresh_summary(engine, conn, s, chat_id) if chat_id_existed else None
    history = _history(conn, chat_id, KEEP_VERBATIM_EXCHANGES)
    user_id, asst_id = new_id(), new_id()
    seq = _last_seq(conn, chat_id)
    conn.execute(
        "INSERT INTO messages(id, chat_id, seq, role, content, status, created_at) "
        "VALUES (?, ?, ?, 'user', ?, 'complete', ?)",
        (user_id, chat_id, seq + 1, body.message, now),
    )
    conn.execute(
        "INSERT INTO messages(id, chat_id, seq, role, content, status, model_id, created_at) "
        "VALUES (?, ?, ?, 'assistant', '', 'streaming', ?, ?)",
        (asst_id, chat_id, seq + 2, s.model.id, now),
    )

    cancel = threading.Event()
    try:
        top_k = body.options.top_k or s.retrieval.top_k
        hits = await asyncio.to_thread(_retrieve, s, app.state.embedder, body.message, top_k, body.options.source_ids)
        hits = [*web_hits, *hits]  # web results first, so the context budget keeps them
        count = getattr(engine, "count_tokens", None)
        packed = pack_sources(hits, s.retrieval.context_tokens, count) if count else pack_sources(hits, s.retrieval.context_tokens)
        messages = build_messages(body.message, packed, history, history_turns=KEEP_VERBATIM_EXCHANGES,
                                  count=count, summary=summary, web=bool(web_hits)) if count else build_messages(
            body.message, packed, history, history_turns=KEEP_VERBATIM_EXCHANGES, summary=summary, web=bool(web_hits))
        sources = [h.source_dict(i) if isinstance(h, web_flow.WebHit) else _source_dict(i, h)
                   for i, h in enumerate(packed, 1)]

        # Snapshot exactly what the model sees, so feedback and training can reproduce it later.
        conn.execute("UPDATE messages SET prompt_json = ?, sources_json = ?, adapter_version = ? WHERE id = ?",
                     (json.dumps(messages, ensure_ascii=False), json.dumps(sources, ensure_ascii=False),
                      engine.state.adapter, asst_id))

        app.state.cancels[f"msg:{asst_id}"] = cancel
        token_q, done = await engine.generate(
            messages,
            max_tokens=body.options.max_tokens or s.model.max_new_tokens,
            temperature=body.options.temperature if body.options.temperature is not None else s.model.temperature,
            top_p=s.model.top_p,
            cancel=cancel,
        )
    except Exception as exc:
        # Never leave the assistant row in 'streaming' if setup fails.
        conn.execute("UPDATE messages SET status='error', error=? WHERE id=?", (str(exc)[:300], asst_id))
        app.state.cancels.pop(f"msg:{asst_id}", None)
        raise AppError("GENERATION_FAILED", 500, "could not prepare the answer") from exc

    async def stream():
        yield _sse("meta", {
            "chat_id": chat_id, "user_message_id": user_id, "assistant_message_id": asst_id,
            "adapter_version": engine.state.adapter, "sources": sources, "web": web_meta,
        })
        parts: list[str] = []
        status, error, finish, tokens_out = "complete", None, "stop", 0
        tokens_in, prompt_tps, gen_tps, peak = 0, None, None, 0.0
        completed = False
        started = time.monotonic()
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                try:
                    tok = await asyncio.wait_for(token_q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if tok is None:
                    break
                parts.append(tok)
                yield _sse("token", {"t": tok})
            result = (await done) or {}
            completed = True
            finish = result.get("finish_reason", "stop")
            tokens_out = result.get("tokens_out", 0)
            tokens_in = result.get("tokens_in", 0)
            prompt_tps, gen_tps = result.get("prompt_tps"), result.get("gen_tps")
            peak = result.get("peak_mem_gb", 0.0)
            if finish == "cancelled":
                status = "cancelled"
        except Exception as exc:  # noqa: BLE001 - reported to the client and stored on the message
            cancel.set()  # stop the engine; nobody reads its token queue any more
            status, error = "error", str(exc)[:300]
            yield _sse("error", {"code": "GENERATION_FAILED", "message": error})
        finally:
            if not completed and status != "error":
                # Client disconnected or the stream was closed early: stop generation and record it.
                cancel.set()
                status = "cancelled"
                finish = "cancelled"
            tokens_out = tokens_out or len(parts)
            latency_ms = int((time.monotonic() - started) * 1000)
            conn.execute(
                "UPDATE messages SET content=?, status=?, error=?, tokens_out=?, latency_ms=?, gen_json=? "
                "WHERE id=?",
                ("".join(parts), status, error, tokens_out, latency_ms,
                 json.dumps({"finish_reason": finish}), asst_id),
            )
            conn.execute("UPDATE chats SET updated_at=? WHERE id=?", (now_iso(), chat_id))
            conn.execute("UPDATE messages SET tokens_in=? WHERE id=?", (tokens_in, asst_id))
            usage.record(conn, kind="chat", ref=asst_id, model_id=s.model.id, adapter=engine.state.adapter,
                         tokens_in=tokens_in, tokens_out=len(parts) if not tokens_out else tokens_out,
                         duration_ms=latency_ms, prompt_tps=prompt_tps, gen_tps=gen_tps, peak_mem_gb=peak,
                         status=status)
            app.state.cancels.pop(f"msg:{asst_id}", None)
        if status != "error":
            yield _sse("done", {"finish_reason": finish, "tokens_out": tokens_out, "latency_ms": latency_ms})

    return EventSourceResponse(stream())


@router.post("/chat/{message_id}/cancel", status_code=204)
def cancel_chat(message_id: str, request: Request) -> Response:
    event = request.app.state.cancels.get(f"msg:{message_id}")
    if event is None:
        raise AppError("NOT_FOUND", 404, "no active generation for that message")
    event.set()
    return Response(status_code=204)


@router.get("/chats")
def list_chats(request: Request) -> list[dict[str, Any]]:
    rows = db.connect(request.app.state.settings.db_path).execute(
        "SELECT c.id, c.title, c.updated_at, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) "
        "AS message_count FROM chats c ORDER BY c.updated_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@router.get("/chats/search")
def search_chats(request: Request, q: str = Query(default="", max_length=200)) -> list[dict[str, Any]]:
    """Chats whose title or any message contains `q` (case-insensitive, literal match)."""
    term = q.strip()
    if not term:
        return list_chats(request)
    pattern = f"%{_like_escape(term)}%"
    rows = db.connect(request.app.state.settings.db_path).execute(
        "SELECT c.id, c.title, c.updated_at, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) "
        "AS message_count FROM chats c WHERE c.title LIKE ? ESCAPE '\\' OR EXISTS ("
        "SELECT 1 FROM messages m WHERE m.chat_id = c.id AND m.content LIKE ? ESCAPE '\\') "
        "ORDER BY c.updated_at DESC LIMIT 100",
        (pattern, pattern),
    ).fetchall()
    return [dict(r) for r in rows]


class ChatPatch(BaseModel):
    title: str = Field(min_length=1, max_length=120)


@router.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, body: ChatPatch, request: Request) -> dict[str, Any]:
    conn = db.connect(request.app.state.settings.db_path)
    cur = conn.execute("UPDATE chats SET title = ? WHERE id = ?", (body.title.strip(), chat_id))
    if cur.rowcount == 0:
        raise AppError("NOT_FOUND", 404, "chat not found")
    return {"id": chat_id, "title": body.title.strip()}


@router.delete("/chats/{chat_id}", status_code=204)
def delete_chat(chat_id: str, request: Request) -> Response:
    """Removes the chat and its messages. Feedback is kept: feedback stores its own snapshot of the prompt and
    answer, and it is the training data. Refused while a reply in this chat is still streaming."""
    app = request.app
    conn = db.connect(app.state.settings.db_path)
    if not conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone():
        raise AppError("NOT_FOUND", 404, "chat not found")
    streaming = conn.execute("SELECT id FROM messages WHERE chat_id = ? AND status = 'streaming'", (chat_id,)).fetchall()
    if streaming or any(k.startswith("msg:") and any(r["id"] == k[4:] for r in streaming) for k in app.state.cancels):
        raise AppError("JOB_RUNNING", 409, "a reply in this chat is still streaming")
    conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    return Response(status_code=204)


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str, request: Request) -> dict[str, Any]:
    conn = db.connect(request.app.state.settings.db_path)
    chat_row = conn.execute("SELECT id, title FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if chat_row is None:
        raise AppError("NOT_FOUND", 404, "chat not found")
    msgs = conn.execute(
        "SELECT m.id, m.role, m.content, m.status, m.sources_json, m.created_at, "
        "f.rating AS fb_rating, f.correction AS fb_correction FROM messages m "
        "LEFT JOIN feedback f ON f.message_id = m.id WHERE m.chat_id = ? ORDER BY m.seq",
        (chat_id,),
    ).fetchall()
    messages = [
        {
            "id": m["id"], "role": m["role"], "content": m["content"], "status": m["status"],
            "sources": json.loads(m["sources_json"]) if m["sources_json"] else [],
            "feedback": ({"rating": m["fb_rating"], "correction": m["fb_correction"]}
                         if m["fb_rating"] is not None else None),
            "created_at": m["created_at"],
        }
        for m in msgs
    ]
    return {"id": chat_row["id"], "title": chat_row["title"], "messages": messages}
