"""SQLite run store for the coding agent: runs, events, pending actions, checkpoints and audit."""
from __future__ import annotations

import enum
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from localrag import db
from localrag.agent.contracts import EPHEMERAL_EVENTS, ActionKind, PendingAction
from localrag.util import now_iso

_RUN_FIELDS = frozenset({"status", "stop_reason", "final_text", "steps", "tokens_in", "tokens_out", "mode", "transcript"})
_CHECKPOINT_STATUSES = frozenset({"active", "undone", "partial"})


def _value(item: Any) -> Any:
    return item.value if isinstance(item, enum.Enum) else item


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


class SqliteRunStore:
    """Implements contracts.RunStore. Every method opens the thread-local connection through db.connect."""

    def __init__(self, db_path: Path):
        self.db_path = db_path

    def _conn(self):
        return db.connect(self.db_path)

    # Runs

    def create_run(self, run_id: str, *, task: str, mode: Any, project_root: str,
                   roles: dict[str, str], budget: dict[str, Any]) -> None:
        now = now_iso()
        self._conn().execute(
            "INSERT INTO agent_runs(id, created_at, updated_at, task, mode, status, project_root, roles_json, budget_json)"
            " VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)",
            (run_id, now, now, task, _value(mode), project_root, _dumps(roles), _dumps(budget)),
        )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn().execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return self._run_dict(row, with_transcript=True)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn().execute(
            "SELECT * FROM agent_runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._run_dict(row, with_transcript=False) for row in rows]

    def update_run(self, run_id: str, **fields: Any) -> None:
        unknown = set(fields) - _RUN_FIELDS
        if unknown:
            raise ValueError(f"unknown run field(s): {', '.join(sorted(unknown))}")
        assignments: list[str] = []
        params: list[Any] = []
        for name, raw in fields.items():
            if name == "transcript":
                assignments.append("transcript_json = ?")
                params.append(_dumps(list(raw)))
            else:
                assignments.append(f"{name} = ?")
                params.append(_value(raw))
        assignments.append("updated_at = ?")
        params.append(now_iso())
        params.append(run_id)
        self._conn().execute(f"UPDATE agent_runs SET {', '.join(assignments)} WHERE id = ?", params)

    def _run_dict(self, row: Any, *, with_transcript: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": row["id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "task": row["task"],
            "mode": row["mode"],
            "status": row["status"],
            "stop_reason": row["stop_reason"],
            "final_text": row["final_text"] if with_transcript else (row["final_text"] or "")[:300],
            "steps": row["steps"],
            "tokens_in": row["tokens_in"],
            "tokens_out": row["tokens_out"],
            "project_root": row["project_root"],
            "roles": json.loads(row["roles_json"]),
            "budget": json.loads(row["budget_json"]),
            "last_seq": row["last_seq"],
        }
        if with_transcript:
            out["transcript"] = json.loads(row["transcript_json"])
        return out

    # Events

    def append_event(self, run_id: str, event: dict[str, Any], *, agent_id: str = "main") -> dict[str, Any]:
        event_type = event.get("type")
        if event_type in EPHEMERAL_EVENTS:
            raise ValueError(f"event type {event_type!r} is not stored")
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT last_seq FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise ValueError(f"no such run: {run_id}")
            seq = row["last_seq"] + 1
            ts = now_iso()
            conn.execute(
                "INSERT INTO agent_events(run_id, seq, created_at, type, agent_id, data_json) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, seq, ts, event_type, agent_id, _dumps(event)),
            )
            conn.execute("UPDATE agent_runs SET last_seq = ? WHERE id = ?", (seq, run_id))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return {**event, "seq": seq, "ts": ts, "run_id": run_id, "agent_id": agent_id}

    def events_after(self, run_id: str, after: int, limit: int = 1000) -> list[dict[str, Any]]:
        rows = self._conn().execute(
            "SELECT run_id, seq, created_at, agent_id, data_json FROM agent_events"
            " WHERE run_id = ? AND seq > ? ORDER BY seq LIMIT ?",
            (run_id, after, limit),
        ).fetchall()
        return [
            {**json.loads(row["data_json"]), "seq": row["seq"], "ts": row["created_at"],
             "run_id": row["run_id"], "agent_id": row["agent_id"]}
            for row in rows
        ]

    # Pending actions

    def add_action(self, action: PendingAction) -> None:
        created = action.created_at or now_iso()
        self._conn().execute(
            "INSERT INTO agent_actions(id, run_id, created_at, kind, payload_json, status, decided_at,"
            " decided_by, hunks_json, note) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)",
            (action.id, action.run_id, created, _value(action.kind), _dumps(action.payload), action.status,
             action.decided_by, None if action.hunks is None else _dumps(list(action.hunks)), action.note),
        )

    def get_action(self, action_id: str) -> PendingAction | None:
        row = self._conn().execute("SELECT * FROM agent_actions WHERE id = ?", (action_id,)).fetchone()
        return None if row is None else self._action(row)

    def pending_actions(self, run_id: str) -> list[PendingAction]:
        rows = self._conn().execute(
            "SELECT * FROM agent_actions WHERE run_id = ? AND status = 'pending' ORDER BY created_at, rowid",
            (run_id,),
        ).fetchall()
        return [self._action(row) for row in rows]

    def resolve_action(self, action_id: str, *, status: str, decided_by: str,
                       hunks: tuple[int, ...] | None = None, note: str = "") -> bool:
        cur = self._conn().execute(
            "UPDATE agent_actions SET status = ?, decided_at = ?, decided_by = ?, hunks_json = ?, note = ?"
            " WHERE id = ? AND status = 'pending'",
            (status, now_iso(), decided_by, None if hunks is None else _dumps(list(hunks)), note, action_id),
        )
        return cur.rowcount == 1

    @staticmethod
    def _action(row: Any) -> PendingAction:
        hunks = None if row["hunks_json"] is None else tuple(json.loads(row["hunks_json"]))
        return PendingAction(
            id=row["id"],
            run_id=row["run_id"],
            kind=ActionKind(row["kind"]),
            payload=json.loads(row["payload_json"]),
            status=row["status"],
            created_at=row["created_at"],
            decided_by=row["decided_by"],
            hunks=hunks,
            note=row["note"],
        )

    # Checkpoints

    def set_checkpoint(self, run_id: str, *, checkpoint_dir: str) -> None:
        self._conn().execute(
            "INSERT OR IGNORE INTO agent_checkpoints(id, run_id, created_at, dir, status)"
            " VALUES (?, ?, ?, ?, 'active')",
            (run_id, run_id, now_iso(), checkpoint_dir),
        )

    def get_checkpoint(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn().execute("SELECT * FROM agent_checkpoints WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else dict(row)

    def set_checkpoint_status(self, run_id: str, status: str) -> None:
        if status not in _CHECKPOINT_STATUSES:
            raise ValueError(f"unknown checkpoint status: {status!r}")
        undone_at = None if status == "active" else now_iso()
        self._conn().execute(
            "UPDATE agent_checkpoints SET status = ?, undone_at = ? WHERE run_id = ?",
            (status, undone_at, run_id),
        )

    # Audit

    def audit(self, *, run_id: str | None, mode: str, action: str, outcome: str, agent_id: str = "main",
              role: str | None = None, model: str | None = None, target: str | None = None,
              detail: dict[str, Any] | None = None) -> None:
        self._conn().execute(
            "INSERT INTO agent_audit(created_at, run_id, agent_id, mode, role, model, action, target, outcome,"
            " detail_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now_iso(), run_id, agent_id, _value(mode), role, model, action, target, outcome,
             _dumps(detail or {})),
        )

    def audit_entries(self, run_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if run_id is None:
            rows = self._conn().execute(
                "SELECT * FROM agent_audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._conn().execute(
                "SELECT * FROM agent_audit WHERE run_id = ? ORDER BY id DESC LIMIT ?", (run_id, limit)
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            entry = dict(row)
            entry["detail"] = json.loads(entry.pop("detail_json"))
            out.append(entry)
        return out

    # Trust ledger (no foreign keys: it survives run deletion, like agent_audit)

    def trust_baselined(self, root: str) -> bool:
        row = self._conn().execute("SELECT 1 FROM agent_trust_roots WHERE project_root = ?", (root,)).fetchone()
        return row is not None

    def trust_baseline(self, root: str, entries: dict[str, str]) -> None:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if conn.execute("SELECT 1 FROM agent_trust_roots WHERE project_root = ?", (root,)).fetchone() is None:
                now = now_iso()
                conn.execute("INSERT INTO agent_trust_roots(project_root, baselined_at) VALUES (?, ?)", (root, now))
                conn.executemany(
                    "INSERT INTO agent_trust(project_root, path, digest, source, run_id, trusted_at)"
                    " VALUES (?, ?, ?, 'baseline', NULL, ?)",
                    [(root, path, digest, now) for path, digest in entries.items()],
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def trusted(self, root: str) -> dict[str, str]:
        rows = self._conn().execute("SELECT path, digest FROM agent_trust WHERE project_root = ?", (root,))
        return {row["path"]: row["digest"] for row in rows.fetchall()}

    def trust(self, root: str, entries: dict[str, str], *, source: str, run_id: str | None) -> None:
        conn = self._conn()
        now = now_iso()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "INSERT INTO agent_trust(project_root, path, digest, source, run_id, trusted_at)"
                " VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(project_root, path) DO UPDATE SET digest = excluded.digest,"
                " source = excluded.source, run_id = excluded.run_id, trusted_at = excluded.trusted_at",
                [(root, path, digest, source, run_id, now) for path, digest in entries.items()],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def watch(self, root: str, paths: Iterable[str], *, reason: str, run_id: str | None) -> None:
        conn = self._conn()
        now = now_iso()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO agent_watch(project_root, path, reason, run_id, added_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [(root, path, reason, run_id, now) for path in paths],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def watched(self, root: str) -> list[str]:
        rows = self._conn().execute("SELECT path FROM agent_watch WHERE project_root = ? ORDER BY path", (root,))
        return [row["path"] for row in rows.fetchall()]

    # Recovery

    def recover_interrupted(self) -> int:
        cur = self._conn().execute(
            "UPDATE agent_runs SET status = 'interrupted', stop_reason = 'interrupted', updated_at = ?"
            " WHERE status IN ('queued','running','waiting')",
            (now_iso(),),
        )
        return cur.rowcount
