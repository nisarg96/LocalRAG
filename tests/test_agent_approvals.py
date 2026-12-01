from __future__ import annotations

import asyncio

import pytest

from localrag.agent.approvals import ApprovalCancelled, ApprovalTimeout, Broker
from localrag.agent.contracts import ActionKind, AgentError, DecisionChoice, Mode
from localrag.agent.store import SqliteRunStore


@pytest.fixture()
def store(settings):
    return SqliteRunStore(settings.db_path)


def _run(store, run_id="run-1"):
    store.create_run(run_id, task="t", mode=Mode.MANUAL, project_root="/proj", roles={}, budget={})


def _edit_payload(hunks=2):
    return {"summary": "edit a.py", "path": "a.py", "blocks": [],
            "hunks": [{"index": i, "diff": f"d{i}"} for i in range(hunks)]}


async def _poll_then_decide(broker, store, run_id, choice, hunks=None, note=""):
    for _ in range(400):
        pending = store.pending_actions(run_id)
        if pending:
            return broker.decide(run_id, pending[0].id, choice, hunks=hunks, note=note)
        await asyncio.sleep(0.005)
    raise AssertionError("no pending action appeared")


async def test_request_and_decide_approve(store):
    _run(store)
    broker = Broker(store)
    cancel = asyncio.Event()
    decided, decision = await asyncio.gather(
        _poll_then_decide(broker, store, "run-1", DecisionChoice.APPROVE),
        broker.request("run-1", ActionKind.EDIT, _edit_payload(), timeout_s=2, cancel=cancel),
    )
    assert decision.choice is DecisionChoice.APPROVE
    assert decision.action_id == decided.id
    assert decision.hunks is None
    assert store.get_action(decided.id).status == "approved"


async def test_decide_wrong_run_not_found(store):
    _run(store, "run-1")
    _run(store, "run-2")
    broker = Broker(store)
    action = broker.open("run-1", ActionKind.EDIT, _edit_payload())
    with pytest.raises(AgentError) as exc:
        broker.decide("run-2", action.id, DecisionChoice.APPROVE)
    assert exc.value.code == "ACTION_NOT_FOUND"


async def test_decision_is_single_use(store):
    _run(store)
    broker = Broker(store)
    action = broker.open("run-1", ActionKind.EDIT, _edit_payload())
    broker.decide("run-1", action.id, DecisionChoice.REJECT, note="no")
    with pytest.raises(AgentError) as exc:
        broker.decide("run-1", action.id, DecisionChoice.APPROVE)
    assert exc.value.code == "ACTION_RESOLVED"


async def test_bad_hunks_rejected(store):
    _run(store)
    broker = Broker(store)
    edit = broker.open("run-1", ActionKind.EDIT, _edit_payload(hunks=2))
    for bad in ([], [0, 0], [2], [-1]):
        with pytest.raises(AgentError) as exc:
            broker.decide("run-1", edit.id, DecisionChoice.APPROVE, hunks=bad)
        assert exc.value.code == "BAD_HUNKS"
    command = broker.open("run-1", ActionKind.COMMAND, {"argv": ["python"], "summary": "x"})
    with pytest.raises(AgentError) as exc:
        broker.decide("run-1", command.id, DecisionChoice.APPROVE, hunks=[0])
    assert exc.value.code == "BAD_HUNKS"
    assert store.get_action(edit.id).status == "pending"


async def test_timeout_expires_action(store):
    _run(store)
    broker = Broker(store)
    action = broker.open("run-1", ActionKind.EDIT, _edit_payload())
    with pytest.raises(ApprovalTimeout):
        await broker.wait(action.id, timeout_s=0.05, cancel=asyncio.Event())
    assert store.pending_actions("run-1") == []
    stored = store.get_action(action.id)
    assert stored.status == "expired"
    assert stored.decided_by == "timeout"


async def test_cancel_while_waiting(store):
    _run(store)
    broker = Broker(store)
    cancel = asyncio.Event()

    async def cancel_soon():
        await asyncio.sleep(0.02)
        cancel.set()

    asyncio.ensure_future(cancel_soon())
    with pytest.raises(ApprovalCancelled):
        await broker.request("run-1", ActionKind.EDIT, _edit_payload(), timeout_s=2, cancel=cancel)
    pending = store.pending_actions("run-1")
    assert len(pending) == 1


async def test_expire_run_rejects_pending(store):
    _run(store)
    broker = Broker(store)
    first = broker.open("run-1", ActionKind.EDIT, _edit_payload())
    second = broker.open("run-1", ActionKind.COMMAND, {"argv": ["python"], "summary": "x"})
    ids = broker.expire_run("run-1", by="mode_switch")
    assert sorted(ids) == sorted([first.id, second.id])
    for action_id in ids:
        stored = store.get_action(action_id)
        assert stored.status == "rejected"
        assert stored.decided_by == "mode_switch"
    assert broker.expire_run("run-1", by="mode_switch") == []


async def test_wait_existing_returns_stored_decision(store):
    _run(store)
    broker = Broker(store)
    action = broker.open("run-1", ActionKind.EDIT, _edit_payload(hunks=3))
    broker.decide("run-1", action.id, DecisionChoice.APPROVE, hunks=[2], note="just this one")
    # Simulates a resume after the decision was stored while the run was not live.
    fresh = Broker(store)
    decision = await fresh.wait_existing(action, timeout_s=0.5, cancel=asyncio.Event())
    assert decision.choice is DecisionChoice.APPROVE
    assert decision.hunks == (2,)
    assert decision.note == "just this one"
