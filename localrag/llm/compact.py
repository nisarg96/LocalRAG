"""Auto-compaction of chat history.

Small models drift into loops when earlier answers are repeated back to them. So a chat keeps only its
last exchange verbatim; older exchanges are folded into a short running summary, produced by the loaded model.
The summary is stored on the chat and only regenerated when new turns have aged out.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from localrag import usage

log = logging.getLogger("localrag.compact")

KEEP_VERBATIM_EXCHANGES = 1
SUMMARY_MAX_CHARS = 600
SUMMARY_PROMPT = (
    "Summarise this conversation in at most 80 words. Keep the facts, decisions and open questions. "
    "Do not add anything that is not in the conversation. Plain sentences, no lists."
)


def exchanges(rows: list[Any]) -> list[dict[str, Any]]:
    """Completed user/assistant pairs in order. rows: messages ordered by seq."""
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows[:-1]):
        nxt = rows[i + 1]
        if row["role"] == "user" and nxt["role"] == "assistant" and nxt["status"] == "complete":
            out.append({"user": row["content"], "assistant": nxt["content"], "assistant_seq": nxt["seq"]})
    return out


async def refresh_summary(engine, conn, settings, chat_id: str) -> str | None:
    """Return the chat's summary, first updating it if older exchanges are not summarised yet."""
    chat = conn.execute("SELECT summary, summary_upto FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if chat is None:
        return None
    current, upto = chat["summary"], chat["summary_upto"] or 0
    rows = conn.execute("SELECT seq, role, content, status FROM messages WHERE chat_id = ? ORDER BY seq",
                        (chat_id,)).fetchall()
    older = exchanges(rows)[:-KEEP_VERBATIM_EXCHANGES] if KEEP_VERBATIM_EXCHANGES else exchanges(rows)
    fresh = [e for e in older if e["assistant_seq"] > upto]
    if not fresh:
        return current
    transcript = "\n".join(f"User: {e['user']}\nAssistant: {e['assistant'][:400]}" for e in fresh)
    prompt = (f"Previous summary:\n{current}\n\n" if current else "") + f"New turns:\n{transcript}"
    messages = [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": prompt}]
    try:
        text, counts = await _generate(engine, messages)
    except Exception:  # noqa: BLE001 - a failed summary must not block the answer; keep the last good one
        log.warning("chat summary failed; keeping the previous summary", exc_info=True)
        return current
    summary = text.strip()[:SUMMARY_MAX_CHARS] or current
    conn.execute("UPDATE chats SET summary = ?, summary_upto = ? WHERE id = ?",
                 (summary, fresh[-1]["assistant_seq"], chat_id))
    usage.record(conn, kind="chat", ref=f"summary:{chat_id}", model_id=settings.model.id,
                 adapter=engine.state.adapter, tokens_in=counts.get("tokens_in", 0),
                 tokens_out=counts.get("tokens_out", 0), status="complete")
    return summary


async def _generate(engine, messages: list[dict]) -> tuple[str, dict[str, Any]]:
    cancel = threading.Event()
    q, done = await engine.generate(messages, max_tokens=160, temperature=0.0, top_p=1.0, cancel=cancel)
    parts: list[str] = []
    while True:
        tok = await q.get()
        if tok is None:
            break
        parts.append(tok)
    result = await asyncio.wait_for(done, timeout=300) or {}
    return "".join(parts), result
