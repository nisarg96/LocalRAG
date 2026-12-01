from __future__ import annotations

import asyncio
import json

import pytest

from localrag.agent.contracts import AgentError, DecisionChoice, Mode
from localrag.agent.manager import RunManager
from tests.test_agent_runner import FakeModels, build

FINAL = json.dumps({"final": "Goal: done"})
EDIT_X = json.dumps({"tool": "propose_edit", "args": {
    "path": "app.py", "blocks": [{"search": "x = 1", "replace": "x = 2"}], "explanation": "bump"}})


def make_manager(settings, tmp_path_factory, models, *, max_active_runs=1, **kwargs):
    deps, project = build(settings, tmp_path_factory, models, **kwargs)
    cancels: dict = {}
    background: set = set()
    manager = RunManager(deps.store, deps.broker, lambda run_id, mode: deps, cancels=cancels,
                         background=background, max_active_runs=max_active_runs)
    return manager, deps, cancels, project


async def wait_for_pending(store, run_id, count=1):
    for _ in range(600):
        pending = store.pending_actions(run_id)
        if len(pending) >= count:
            return pending
        await asyncio.sleep(0.005)
    raise AssertionError("no approval was requested")


async def collect(manager, run_id, after=0):
    return [event async for event in manager.stream(run_id, after)]


async def test_start_registers_cancel_key_and_removes_after(settings, tmp_path_factory):
    manager, _, cancels, _ = make_manager(settings, tmp_path_factory, FakeModels([FINAL]))
    run_id = await manager.start("read the app", Mode.PLAN)
    assert f"agent:{run_id}" in cancels
    await manager.wait(run_id)
    assert f"agent:{run_id}" not in cancels
    assert manager.live(run_id) is None


async def test_max_active_runs_busy(settings, tmp_path_factory):
    manager, deps, _, _ = make_manager(settings, tmp_path_factory, FakeModels([EDIT_X, FINAL]))
    run_id = await manager.start("fix", Mode.MANUAL)
    await wait_for_pending(deps.store, run_id)
    with pytest.raises(AgentError) as exc:
        await manager.start("second", Mode.PLAN)
    assert exc.value.code == "AGENT_BUSY"
    action = deps.store.pending_actions(run_id)[0]
    manager.decide(run_id, action.id, DecisionChoice.APPROVE, hunks=None)
    await manager.wait(run_id)
    assert deps.store.get_run(run_id)["status"] == "done"


async def test_stream_replays_then_follows_and_ends_on_stopped(settings, tmp_path_factory):
    manager, deps, _, _ = make_manager(settings, tmp_path_factory, FakeModels([EDIT_X, FINAL]))
    run_id = await manager.start("fix", Mode.MANUAL)
    action = (await wait_for_pending(deps.store, run_id))[0]
    collected: list[dict] = []

    async def consume():
        async for event in manager.stream(run_id, 0):
            collected.append(event)

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    manager.decide(run_id, action.id, DecisionChoice.APPROVE, hunks=None)
    await asyncio.wait_for(consumer, 5)
    seqs = [event["seq"] for event in collected if event["seq"] is not None]
    assert seqs == list(range(1, len(seqs) + 1))
    assert collected[-1]["type"] == "stopped"
    assert collected[-1]["reason"] == "completed"
    assert sum(1 for event in collected if event["type"] == "stopped") == 1


async def test_stream_after_seq(settings, tmp_path_factory):
    manager, _, _, _ = make_manager(settings, tmp_path_factory, FakeModels([FINAL]))
    run_id = await manager.start("read", Mode.PLAN)
    await manager.wait(run_id)
    everything = await collect(manager, run_id, 0)
    last = everything[-1]["seq"]
    later = await collect(manager, run_id, 3)
    assert [event["seq"] for event in later] == list(range(4, last + 1))
    assert later[-1]["type"] == "stopped"


async def test_stream_replays_past_old_stopped_for_resumed_run(settings, tmp_path_factory):
    manager, deps, _, _ = make_manager(settings, tmp_path_factory, FakeModels([EDIT_X, FINAL]))
    run_id = await manager.start("fix", Mode.MANUAL)
    await wait_for_pending(deps.store, run_id)
    await manager.shutdown()
    assert deps.store.get_run(run_id)["status"] == "interrupted"
    await manager.resume(run_id)
    collected: list[dict] = []

    async def consume():
        async for event in manager.stream(run_id, 0):
            collected.append(event)

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    action = (await wait_for_pending(deps.store, run_id))[0]
    manager.decide(run_id, action.id, DecisionChoice.APPROVE, hunks=None)
    await asyncio.wait_for(consumer, 5)
    stops = [event for event in collected if event["type"] == "stopped"]
    assert [stop["reason"] for stop in stops] == ["interrupted", "completed"]
    assert collected[-1]["type"] == "stopped" and collected[-1]["reason"] == "completed"


async def test_resume_requires_interrupted(settings, tmp_path_factory):
    manager, _, _, _ = make_manager(settings, tmp_path_factory, FakeModels([FINAL]))
    run_id = await manager.start("read", Mode.PLAN)
    await manager.wait(run_id)
    with pytest.raises(AgentError) as exc:
        await manager.resume(run_id)
    assert exc.value.code == "RUN_NOT_RESUMABLE"


async def test_discard_and_undo_rules(settings, tmp_path_factory):
    manager, deps, _, project = make_manager(settings, tmp_path_factory, FakeModels([EDIT_X, FINAL]))
    run_id = await manager.start("fix", Mode.MANUAL)
    action = (await wait_for_pending(deps.store, run_id))[0]
    with pytest.raises(AgentError) as exc:
        manager.discard(run_id)
    assert exc.value.code == "RUN_LIVE"
    manager.decide(run_id, action.id, DecisionChoice.APPROVE, hunks=None)
    await manager.wait(run_id)
    assert (project / "app.py").read_text() == "x = 2\n"

    result = manager.undo(run_id)
    assert "app.py" in result.restored
    assert (project / "app.py").read_text() == "x = 1\n"
    with pytest.raises(AgentError) as exc:
        manager.undo(run_id)
    assert exc.value.code == "ALREADY_UNDONE"
    assert [event["type"] for event in deps.store.events_after(run_id, 0)][-1] == "undo"


async def test_set_mode_on_finished_run(settings, tmp_path_factory):
    manager, _, _, _ = make_manager(settings, tmp_path_factory, FakeModels([FINAL]))
    run_id = await manager.start("read", Mode.PLAN)
    await manager.wait(run_id)
    with pytest.raises(AgentError) as exc:
        manager.set_mode(run_id, Mode.MANUAL)
    assert exc.value.code == "RUN_FINISHED"


async def test_shutdown_interrupts_live_runs(settings, tmp_path_factory):
    manager, deps, _, project = make_manager(settings, tmp_path_factory, FakeModels([EDIT_X, EDIT_X]),
                                             max_active_runs=2)
    first = await manager.start("fix", Mode.MANUAL)
    second = await manager.start("fix again", Mode.MANUAL)
    pending = await wait_for_pending(deps.store, first, count=1)
    await wait_for_pending(deps.store, second, count=1)

    manager.cancel(second)
    await manager.wait(second)
    assert deps.store.get_run(second)["stop_reason"] == "cancelled"
    rejected = deps.store.pending_actions(second)
    assert rejected == []
    cancelled_actions = [a for a in deps.store.audit_entries(second) if a["action"] == "run_stop"]
    assert cancelled_actions and cancelled_actions[0]["outcome"] == "cancelled"

    await manager.shutdown()
    row = deps.store.get_run(first)
    assert row["status"] == "interrupted"
    assert row["stop_reason"] == "interrupted"
    still_pending = deps.store.pending_actions(first)
    assert [action.id for action in still_pending] == [pending[0].id]
    assert (project / "app.py").read_text() == "x = 1\n"
