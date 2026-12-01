"""SQLite connection factory, sqlite-vec loading, and migration runner."""
from __future__ import annotations

import sqlite3
import threading
from importlib import resources
from pathlib import Path

MIGRATIONS = [
    (1, "001_init.sql"),
    (2, "002_usage.sql"),
    (3, "003_chat_summary.sql"),
    (4, "004_web.sql"),
    (5, "005_agent.sql"),
    (6, "006_agent_trust.sql"),
    (7, "007_drop_agent.sql"),
]
SCHEMA_VERSION = MIGRATIONS[-1][0]
_local = threading.local()


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")


def _load_vec(conn: sqlite3.Connection) -> None:
    import sqlite_vec

    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)


def connect(db_path: Path) -> sqlite3.Connection:
    """Thread-local connection. Each thread gets its own; SQLite is not shared across threads."""
    conns: dict[str, sqlite3.Connection] = getattr(_local, "conns", {})
    key = str(db_path)
    conn = conns.get(key)
    if conn is None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(key, timeout=5.0, check_same_thread=True, isolation_level=None)
        conn.row_factory = sqlite3.Row
        _apply_pragmas(conn)
        _load_vec(conn)
        conns[key] = conn
        _local.conns = conns
    return conn


def migrate(db_path: Path) -> int:
    """Apply pending migrations. Returns the schema version after migration."""
    conn = connect(db_path)
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
    ).fetchone()
    current = 0
    if has_meta:
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        current = int(row["value"]) if row else 0
    if current >= SCHEMA_VERSION:
        return current
    for version, filename in MIGRATIONS:
        if version <= current:
            continue
        sql = resources.files("localrag.migrations").joinpath(filename).read_text(encoding="utf-8")
        conn.execute("BEGIN IMMEDIATE")
        try:
            for stmt in _split_sql(sql):
                conn.execute(stmt)
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(version),),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return SCHEMA_VERSION


def _split_sql(sql: str) -> list[str]:
    """Split a migration file into statements. Handles CREATE TRIGGER ... END; blocks."""
    stmts: list[str] = []
    buf: list[str] = []
    in_trigger = False
    for raw in sql.splitlines():
        line = raw.strip()
        if not line or line.startswith("--"):
            continue
        buf.append(raw)
        upper = line.upper()
        if upper.startswith("CREATE TRIGGER"):
            in_trigger = True
        if in_trigger:
            if upper == "END;":
                stmts.append("\n".join(buf).rstrip().rstrip(";"))
                buf, in_trigger = [], False
        elif line.endswith(";"):
            stmts.append("\n".join(buf).rstrip().rstrip(";"))
            buf = []
    return [s for s in stmts if s.strip()]
