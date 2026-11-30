"""Web settings (policy) and the audit log of outbound search requests. Both live in the local SQLite DB."""
from __future__ import annotations

import sqlite3
from typing import Any

from localrag.util import now_iso

POLICIES = ("ask", "always", "never")
DEFAULT_POLICY = "ask"
POLICY_KEY = "web_policy"
LOG_LIMIT = 100


def get_policy(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (POLICY_KEY,)).fetchone()
    value = row["value"] if row else DEFAULT_POLICY
    return value if value in POLICIES else DEFAULT_POLICY


def set_policy(conn: sqlite3.Connection, policy: str) -> None:
    if policy not in POLICIES:
        raise ValueError(f"unknown web policy: {policy}")
    conn.execute("INSERT INTO app_settings(key, value) VALUES (?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (POLICY_KEY, policy))


def audit_start(conn: sqlite3.Connection, chat_id: str | None, query: str, decision: str) -> int:
    """Recorded before the request is sent, so a request that dies mid-way is still in the log."""
    cur = conn.execute(
        "INSERT INTO web_requests(created_at, chat_id, query, decision, result_count, status) "
        "VALUES (?, ?, ?, ?, 0, 'pending')", (now_iso(), chat_id, query, decision))
    return int(cur.lastrowid)


def audit_finish(conn: sqlite3.Connection, request_id: int, status: str, result_count: int) -> None:
    conn.execute("UPDATE web_requests SET status = ?, result_count = ? WHERE id = ?",
                 (status, result_count, request_id))


def recent_requests(conn: sqlite3.Connection, limit: int = LOG_LIMIT) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT id, created_at, chat_id, query, decision, result_count, status FROM web_requests "
        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
