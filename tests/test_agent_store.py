from __future__ import annotations

import pytest

from localrag import db
from localrag.agent.contracts import ActionKind, Mode, PendingAction, RunStatus
from localrag.agent.store import SqliteRunStore


@pytest.fixture()
def store(settings):
    return SqliteRunStore(settings.db_path)


def _new_run(store, run_id="run-1", task="fix the bug"):
    store.create_run(run_id, task=task, mode=Mode.PLAN, project_root="/proj",
                     roles={"planner": "m1"}, budget={"max_steps": 10})


def _action(run_id="run-1", action_id="act-1"):
    return PendingAction(id=action_id, run_id=run_id, kind=ActionKind.EDIT,
                         payload={"path": "a.py"}, created_at="2026-01-01T00:00:00+00:00")


def test_migration_creates_agent_tables(settings):
    conn = db.connect(settings.db_path)
    names = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in ("agent_runs", "agent_events", "agent_actions", "agent_checkpoints", "agent_audit",
                  "agent_trust_roots", "agent_trust", "agent_watch"):
        assert table in names
    row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    assert row["value"] == "6"


def test_trust_baseline_is_written_once(store):
    store.trust_baseline("/proj", {"app.py": "aaa"})
    assert store.trust_baselined("/proj")
    store.trust_baseline("/proj", {"other.py": "bbb"})
    assert store.trusted("/proj") == {"app.py": "aaa"}
    assert not store.trust_baselined("/elsewhere")


def test_trust_upsert_and_watch_roundtrip(store):
    store.trust_baseline("/proj", {"app.py": "aaa"})
    store.trust("/proj", {"app.py": "bbb", "conftest.py": "ccc"}, source="approved_edit", run_id="run-1")
    assert store.trusted("/proj") == {"app.py": "bbb", "conftest.py": "ccc"}
    store.watch("/proj", ["notes.md", "a.py"], reason="auto_edit", run_id="run-1")
    store.watch("/proj", ["a.py"], reason="command_write", run_id="run-2")  # INSERT OR IGNORE
    assert store.watched("/proj") == ["a.py", "notes.md"]
    assert store.watched("/elsewhere") == []


def test_create_get_and_list_runs_newest_first(store):
    _new_run(store, "run-a", task="first")
    _new_run(store, "run-b", task="second")
    run = store.get_run("run-a")
    assert run["status"] == "queued"
    assert run["roles"] == {"planner": "m1"}
    assert run["budget"] == {"max_steps": 10}
    assert run["transcript"] == []
    ids = [row["id"] for row in store.list_runs()]
    assert ids == ["run-b", "run-a"]
    assert "transcript" not in store.list_runs()[0]


def test_update_run_rejects_unknown_fields(store):
    _new_run(store)
    with pytest.raises(ValueError):
        store.update_run("run-1", task="x")


def test_update_run_stores_transcript_and_enums(store):
    _new_run(store)
    transcript = [{"role": "user", "text": "hi"}]
    store.update_run("run-1", status=RunStatus.WAITING, transcript=transcript)
    run = store.get_run("run-1")
    assert run["status"] == "waiting"
    assert run["transcript"] == transcript
    assert store.list_runs()[0]["status"] == "waiting"


def test_append_event_assigns_increasing_seq(store):
    _new_run(store)
    seqs = [store.append_event("run-1", {"type": "status", "n": n})["seq"] for n in range(3)]
    assert seqs == [1, 2, 3]
    assert store.get_run("run-1")["last_seq"] == 3


def test_events_after_returns_enriched_events_in_order(store):
    _new_run(store)
    for n in range(3):
        store.append_event("run-1", {"type": "status", "n": n})
    events = store.events_after("run-1", 1)
    assert [e["seq"] for e in events] == [2, 3]
    assert all(e["run_id"] == "run-1" and e["agent_id"] == "main" and e["ts"] for e in events)
    assert events[0]["n"] == 1


def test_append_event_refuses_ephemeral(store):
    _new_run(store)
    with pytest.raises(ValueError):
        store.append_event("run-1", {"type": "model_delta", "text": "x"})


def test_resolve_action_is_single_use(store):
    _new_run(store)
    store.add_action(_action())
    assert store.resolve_action("act-1", status="approved", decided_by="user", hunks=(0, 2), note="ok") is True
    assert store.resolve_action("act-1", status="rejected", decided_by="user") is False
    action = store.get_action("act-1")
    assert action.status == "approved"
    assert action.hunks == (0, 2)
    assert action.decided_by == "user"
    assert action.note == "ok"


def test_pending_actions_lists_only_pending_for_run(store):
    _new_run(store, "run-1")
    _new_run(store, "run-2")
    store.add_action(_action("run-1", "a1"))
    store.add_action(_action("run-1", "a2"))
    store.add_action(_action("run-2", "a3"))
    store.resolve_action("a2", status="rejected", decided_by="user")
    assert [a.id for a in store.pending_actions("run-1")] == ["a1"]


def test_checkpoint_roundtrip_and_status(store):
    _new_run(store)
    store.set_checkpoint("run-1", checkpoint_dir="/cp/run-1")
    cp = store.get_checkpoint("run-1")
    assert cp["dir"] == "/cp/run-1"
    assert cp["status"] == "active"
    assert cp["undone_at"] is None
    store.set_checkpoint_status("run-1", "undone")
    cp = store.get_checkpoint("run-1")
    assert cp["status"] == "undone"
    assert cp["undone_at"]


def test_audit_entries_newest_first_and_filter_by_run(store):
    _new_run(store, "run-1")
    _new_run(store, "run-2")
    store.audit(run_id="run-1", mode="plan", action="run_start", outcome="ok", detail={"n": 1})
    store.audit(run_id="run-2", mode="auto", action="run_start", outcome="ok")
    store.audit(run_id="run-1", mode="plan", action="run_stop", outcome="ok")
    all_rows = store.audit_entries()
    assert [r["action"] for r in all_rows] == ["run_stop", "run_start", "run_start"]
    only_one = store.audit_entries("run-1")
    assert [r["action"] for r in only_one] == ["run_stop", "run_start"]
    assert only_one[1]["detail"] == {"n": 1}


def test_recover_interrupted_marks_live_runs_and_keeps_pending_actions(store):
    for run_id, status in (("q", RunStatus.QUEUED), ("r", RunStatus.RUNNING),
                           ("w", RunStatus.WAITING), ("d", RunStatus.DONE)):
        _new_run(store, run_id)
        store.update_run(run_id, status=status)
    store.add_action(_action("w", "pending-1"))
    assert store.recover_interrupted() == 3
    assert store.get_run("q")["status"] == "interrupted"
    assert store.get_run("w")["stop_reason"] == "interrupted"
    assert store.get_run("d")["status"] == "done"
    assert store.get_action("pending-1").status == "pending"


def test_audit_survives_run_delete(store, settings):
    _new_run(store)
    store.append_event("run-1", {"type": "status"})
    store.add_action(_action())
    store.audit(run_id="run-1", mode="plan", action="run_start", outcome="ok")
    conn = db.connect(settings.db_path)
    conn.execute("DELETE FROM agent_runs WHERE id = 'run-1'")
    assert conn.execute("SELECT COUNT(*) FROM agent_events").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM agent_actions").fetchone()[0] == 0
    assert len(store.audit_entries("run-1")) == 1
