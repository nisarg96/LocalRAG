"""Token usage tracking and analysis.

Every model call writes one row to usage_events: chat answers, training runs, quality probes and self-anchor
generations. Counts come from the model itself (MLX reports prompt and generated token counts), not estimates.
"""
from __future__ import annotations

from typing import Any

from localrag.util import now_iso

KINDS = ("chat", "train", "probe", "anchor")


def record(conn, *, kind: str, ref: str | None, model_id: str | None, adapter: str | None,
           tokens_in: int, tokens_out: int, duration_ms: int | None = None, prompt_tps: float | None = None,
           gen_tps: float | None = None, peak_mem_gb: float | None = None, status: str | None = None) -> int:
    if kind not in KINDS:
        raise ValueError(f"unknown usage kind: {kind}")
    cur = conn.execute(
        "INSERT INTO usage_events(created_at, kind, ref, model_id, adapter, tokens_in, tokens_out, duration_ms, "
        "prompt_tps, gen_tps, peak_mem_gb, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (now_iso(), kind, ref, model_id, adapter, int(tokens_in or 0), int(tokens_out or 0), duration_ms,
         prompt_tps, gen_tps, peak_mem_gb, status),
    )
    return cur.lastrowid


def _rows(conn, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(sql, args).fetchall()]


def summary(conn, days: int, context_window: int) -> dict[str, Any]:
    """Totals, per-kind breakdown, daily series, chat efficiency and the heaviest chats for the last `days` days."""
    # created_at is ISO 8601 with a "T" (util.now_iso); datetime('now') uses a space and would compare wrongly.
    since = f"strftime('%Y-%m-%dT%H:%M:%S', 'now', '-{int(days)} days')"
    totals = _rows(conn, f"SELECT COUNT(*) AS calls, COALESCE(SUM(tokens_in),0) AS tokens_in, "
                         f"COALESCE(SUM(tokens_out),0) AS tokens_out FROM usage_events WHERE created_at >= {since}")[0]
    totals["tokens_total"] = totals["tokens_in"] + totals["tokens_out"]

    by_kind = {k: {"calls": 0, "tokens_in": 0, "tokens_out": 0} for k in KINDS}
    for r in _rows(conn, f"SELECT kind, COUNT(*) AS calls, SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out "
                         f"FROM usage_events WHERE created_at >= {since} GROUP BY kind"):
        by_kind[r["kind"]] = {"calls": r["calls"], "tokens_in": r["tokens_in"] or 0, "tokens_out": r["tokens_out"] or 0}

    by_day = _rows(conn, f"SELECT substr(created_at,1,10) AS day, COUNT(*) AS calls, SUM(tokens_in) AS tokens_in, "
                         f"SUM(tokens_out) AS tokens_out FROM usage_events WHERE created_at >= {since} "
                         f"GROUP BY day ORDER BY day")

    chat = _rows(conn, f"SELECT COUNT(*) AS answers, AVG(tokens_in) AS avg_prompt, MAX(tokens_in) AS max_prompt, "
                       f"AVG(tokens_out) AS avg_out, AVG(gen_tps) AS avg_gen_tps, AVG(duration_ms) AS avg_latency_ms, "
                       f"SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END) AS cancelled "
                       f"FROM usage_events WHERE kind='chat' AND created_at >= {since}")[0]
    answers = chat["answers"] or 0
    avg_prompt = chat["avg_prompt"] or 0
    efficiency = {
        "answers": answers,
        "cancelled": chat["cancelled"] or 0,
        "avg_prompt_tokens": round(avg_prompt, 1),
        "max_prompt_tokens": chat["max_prompt"] or 0,
        "avg_output_tokens": round(chat["avg_out"] or 0, 1),
        "avg_gen_tokens_per_s": round(chat["avg_gen_tps"], 1) if chat["avg_gen_tps"] else None,
        "avg_latency_ms": round(chat["avg_latency_ms"]) if chat["avg_latency_ms"] else None,
        "context_window": context_window,
        "avg_context_used_pct": round(100 * avg_prompt / context_window, 1) if context_window else None,
        "max_context_used_pct": round(100 * (chat["max_prompt"] or 0) / context_window, 1) if context_window else None,
    }

    heaviest = _rows(conn, f"SELECT m.chat_id AS chat_id, c.title AS title, SUM(u.tokens_in + u.tokens_out) AS tokens, "
                           f"COUNT(*) AS calls FROM usage_events u JOIN messages m ON m.id = u.ref "
                           f"JOIN chats c ON c.id = m.chat_id WHERE u.kind='chat' AND u.created_at >= {since} "
                           f"GROUP BY m.chat_id ORDER BY tokens DESC LIMIT 5")

    training = _rows(conn, f"SELECT ref AS version, tokens_in AS trained_tokens, duration_ms, gen_tps AS tokens_per_s, "
                           f"status, created_at FROM usage_events WHERE kind='train' AND created_at >= {since} "
                           f"ORDER BY id DESC LIMIT 10")

    return {"window_days": days, "totals": totals, "by_kind": by_kind, "by_day": by_day,
            "chat": efficiency, "heaviest_chats": heaviest, "training": training}
