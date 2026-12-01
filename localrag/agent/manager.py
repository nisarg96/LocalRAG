"""Run manager: starts, resumes, cancels and streams agent runs. Lives on the event loop.

Every public method that changes state is called on the event loop thread (routes are async).
"""
from __future__ import annotations

import asyncio
import dataclasses
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from typing import Any

from localrag.agent.approvals import Broker, assert_loop_thread
from localrag.agent.contracts import (
    TERMINAL_STATUSES,
    AgentError,
    DecisionChoice,
    Mode,
    PendingAction,
    RunStatus,
    RunStore,
    UndoResult,
    make_event,
)
from localrag.agent.runner import AgentRun, RunDeps

SHUTDOWN_GRACE_S = 5.0
STREAM_POLL_S = 1.0
REPLAY_BATCH = 500


def _as_mode(value: Mode | str) -> Mode:
    try:
        return value if isinstance(value, Mode) else Mode(value)
    except ValueError as exc:
        raise AgentError("BAD_MODE", f"unknown mode {value!r}") from exc


class RunManager:
    def __init__(self, store: RunStore, broker: Broker, deps_factory: Callable[[str, Mode], RunDeps], *,
                 cancels: dict[str, Any], background: set[asyncio.Task],
                 max_active_runs: int = 1, default_mode: Mode = Mode.MANUAL):
        self.store = store
        self.broker = broker
        self.deps_factory = deps_factory
        self.cancels = cancels
        self.background = background
        self.max_active_runs = max_active_runs
        self.default_mode = default_mode
        self._live: dict[str, AgentRun] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    # ---- lookups ----

    def live(self, run_id: str) -> AgentRun | None:
        return self._live.get(run_id)

    def live_count(self) -> int:
        return len(self._live)

    # ---- helpers ----

    def _deps(self, run_id: str, mode: Mode, max_steps: int | None) -> RunDeps:
        deps = self.deps_factory(run_id, mode)
        if max_steps is not None:
            deps = dataclasses.replace(deps, budget=dataclasses.replace(deps.budget, max_steps=max_steps))
        return deps

    def _launch(self, run: AgentRun) -> None:
        key = f"agent:{run.run_id}"
        self._live[run.run_id] = run
        self.cancels[key] = run.cancel_event
        task = asyncio.get_running_loop().create_task(run.execute())
        self._tasks[run.run_id] = task
        self.background.add(task)

        def _done(finished: asyncio.Task) -> None:
            self.background.discard(finished)
            self.cancels.pop(key, None)
            self._live.pop(run.run_id, None)
            self._tasks.pop(run.run_id, None)

        task.add_done_callback(_done)

    def _row(self, run_id: str) -> dict[str, Any]:
        row = self.store.get_run(run_id)
        if row is None:
            raise AgentError("RUN_NOT_FOUND", "no such run")
        return row

    # ---- commands ----

    async def start(self, task: str, mode: Mode | None = None, *, max_steps: int | None = None) -> str:
        assert_loop_thread()
        if self.live_count() >= self.max_active_runs:
            raise AgentError("AGENT_BUSY", "another agent run is still active; wait for it to finish")
        chosen = _as_mode(mode) if mode is not None else self.default_mode
        run_id = uuid.uuid4().hex
        deps = self._deps(run_id, chosen, max_steps)
        self.store.create_run(run_id, task=task, mode=chosen, project_root=str(deps.workspace.root),
                              roles=deps.models.describe(), budget=asdict(deps.budget))
        self._launch(AgentRun(run_id, task, chosen, deps))
        return run_id

    async def resume(self, run_id: str) -> None:
        assert_loop_thread()
        row = self._row(run_id)
        if row["status"] != RunStatus.INTERRUPTED.value:
            raise AgentError("RUN_NOT_RESUMABLE", "only an interrupted run can be resumed")
        if self.live_count() >= self.max_active_runs:
            raise AgentError("AGENT_BUSY", "another agent run is still active; wait for it to finish")
        mode = _as_mode(row["mode"])
        deps = self._deps(run_id, mode, None)
        run = AgentRun(run_id, row["task"], mode, deps, transcript=row["transcript"],
                       steps_done=row["steps"], tokens_used=row["tokens_in"] + row["tokens_out"])
        self._launch(run)

    def cancel(self, run_id: str) -> str:
        assert_loop_thread()
        run = self._live.get(run_id)
        if run is not None:
            run.cancel()
            return "stopping"
        return self._row(run_id)["status"]

    def set_mode(self, run_id: str, mode: Mode) -> Mode:
        assert_loop_thread()
        chosen = _as_mode(mode)
        run = self._live.get(run_id)
        if run is not None:
            run.request_mode(chosen)
            return chosen
        row = self._row(run_id)
        if row["status"] in {status.value for status in TERMINAL_STATUSES}:
            raise AgentError("RUN_FINISHED", "this run has finished; its mode can no longer change")
        self.store.update_run(run_id, mode=chosen.value)
        return chosen

    def decide(self, run_id: str, action_id: str, choice: DecisionChoice, *,
               hunks: list[int] | tuple[int, ...] | None, note: str = "") -> PendingAction:
        assert_loop_thread()
        return self.broker.decide(run_id, action_id, choice, hunks=hunks, note=note)

    def discard(self, run_id: str) -> None:
        assert_loop_thread()
        if self.live(run_id) is not None:
            raise AgentError("RUN_LIVE", "stop this run before discarding it")
        row = self._row(run_id)
        self.broker.expire_run(run_id, by="discard")
        self.store.update_run(run_id, status=RunStatus.DISCARDED.value, stop_reason="discarded")
        self.store.audit(run_id=run_id, mode=row["mode"], action="discard", outcome="ok")

    def undo(self, run_id: str, *, force: bool = False) -> UndoResult:
        assert_loop_thread()
        if self.live(run_id) is not None:
            raise AgentError("RUN_LIVE", "stop this run before undoing it")
        row = self._row(run_id)
        if self.store.get_checkpoint(run_id) is None:
            raise AgentError("NO_CHECKPOINT", "this run changed no files")
        mode = _as_mode(row["mode"])
        checkpoints = self._deps(run_id, mode, None).checkpoints
        result = checkpoints.undo(run_id, force=force)
        self.store.set_checkpoint_status(run_id, "undone")
        self.store.append_event(run_id, make_event(
            "undo", restored=list(result.restored), removed=list(result.removed),
            conflicts=list(result.conflicts), forced=force))
        self.store.audit(run_id=run_id, mode=row["mode"], action="undo", outcome="ok",
                         detail={"restored": list(result.restored), "removed": list(result.removed),
                                 "conflicts": list(result.conflicts), "forced": force})
        return result

    # ---- reads ----

    def detail(self, run_id: str) -> dict[str, Any]:
        row = self._row(run_id)
        run = {key: value for key, value in row.items() if key != "transcript"}
        pending = [
            {"id": action.id, "kind": action.kind.value, "payload": action.payload,
             "created_at": action.created_at}
            for action in self.store.pending_actions(run_id)
        ]
        return {"run": run, "pending": pending, "checkpoint": self.store.get_checkpoint(run_id),
                "live": self.live(run_id) is not None}

    async def stream(self, run_id: str, after: int = 0) -> AsyncIterator[dict[str, Any]]:
        self._row(run_id)
        run = self._live.get(run_id)
        queue = run.subscribe() if run is not None else None
        last = after
        try:
            # Replay everything persisted after `after`. A persisted stopped event does not end the replay:
            # an interrupted run keeps its old stopped event, and the resumed run continues after it.
            while True:
                batch = self.store.events_after(run_id, last, limit=REPLAY_BATCH)
                if not batch:
                    break
                for event in batch:
                    last = event["seq"]
                    yield event
            if queue is None:
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=STREAM_POLL_S)
                except asyncio.TimeoutError:
                    if self._live.get(run_id) is None and queue.empty():
                        return
                    continue
                seq = event.get("seq")
                if seq is not None and seq <= last:
                    if event["type"] == "stopped":
                        return
                    continue
                if seq is not None:
                    last = seq
                yield event
                if event["type"] == "stopped":
                    return
        finally:
            if run is not None and queue is not None:
                run.unsubscribe(queue)

    async def wait(self, run_id: str, timeout: float | None = None) -> None:
        task = self._tasks.get(run_id)
        if task is None:
            return
        await asyncio.wait({task}, timeout=timeout)

    async def shutdown(self) -> None:
        assert_loop_thread()
        runs = list(self._live.values())
        for run in runs:
            run.interrupt()
        tasks = [self._tasks[run.run_id] for run in runs if run.run_id in self._tasks]
        if tasks:
            await asyncio.wait(tasks, timeout=SHUTDOWN_GRACE_S)
