"""Approval broker: persists pending actions, parks the run until a decision, and resolves decisions.

Every public method runs on the event loop thread. Futures are created on the running loop only.
"""
from __future__ import annotations

import asyncio
import secrets
from collections.abc import Sequence
from typing import Any

from localrag.agent.contracts import (
    ActionKind,
    AgentError,
    Decision,
    DecisionChoice,
    PendingAction,
    RunStore,
)


def assert_loop_thread() -> None:
    """Raise RuntimeError when called outside a running event loop (for example from a worker thread)."""
    asyncio.get_running_loop()


class ApprovalTimeout(Exception):
    def __init__(self, action_id: str):
        super().__init__(f"approval {action_id} timed out")
        self.action_id = action_id


class ApprovalCancelled(Exception):
    def __init__(self, action_id: str):
        super().__init__(f"approval {action_id} was cancelled while waiting")
        self.action_id = action_id


def _decision_from(action: PendingAction) -> Decision:
    choice = DecisionChoice.APPROVE if action.status == "approved" else DecisionChoice.REJECT
    return Decision(action_id=action.id, choice=choice, hunks=action.hunks, note=action.note,
                    by=action.decided_by or "user")


class Broker:  # implements contracts.ApprovalBroker
    def __init__(self, store: RunStore):
        self.store = store
        self._futures: dict[str, asyncio.Future[Decision]] = {}

    def open(self, run_id: str, kind: ActionKind, payload: dict[str, Any]) -> PendingAction:
        """Persist a new pending action and register its Future. The runner emits approval_required next."""
        assert_loop_thread()
        action = PendingAction(id=secrets.token_urlsafe(16), run_id=run_id, kind=kind, payload=payload)
        self.store.add_action(action)
        self._futures[action.id] = asyncio.get_running_loop().create_future()
        return action

    async def wait(self, action_id: str, *, timeout_s: float, cancel: asyncio.Event) -> Decision:
        """Wait for the decision on a persisted action. Returns at once when it is no longer pending."""
        assert_loop_thread()
        current = self.store.get_action(action_id)
        if current is None:
            raise AgentError("ACTION_NOT_FOUND", "no such pending action")
        if current.status != "pending":
            return _decision_from(current)
        fut = self._futures.get(action_id)
        if fut is None:
            fut = asyncio.get_running_loop().create_future()
            self._futures[action_id] = fut
        cancel_task = asyncio.ensure_future(cancel.wait())
        try:
            await asyncio.wait({fut, cancel_task}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        finally:
            cancel_task.cancel()
        if fut.done():
            self._futures.pop(action_id, None)
            return fut.result()
        self._futures.pop(action_id, None)
        if cancel.is_set():
            raise ApprovalCancelled(action_id)
        if self.store.resolve_action(action_id, status="expired", decided_by="timeout"):
            raise ApprovalTimeout(action_id)
        decided = self.store.get_action(action_id)
        if decided is None:
            raise AgentError("ACTION_NOT_FOUND", "no such pending action")
        return _decision_from(decided)

    async def request(self, run_id: str, kind: ActionKind, payload: dict[str, Any], *,
                      timeout_s: float, cancel: asyncio.Event) -> Decision:
        action = self.open(run_id, kind, payload)
        return await self.wait(action.id, timeout_s=timeout_s, cancel=cancel)

    async def wait_existing(self, action: PendingAction, *, timeout_s: float, cancel: asyncio.Event) -> Decision:
        return await self.wait(action.id, timeout_s=timeout_s, cancel=cancel)

    def decide(self, run_id: str, action_id: str, choice: DecisionChoice, *,
               hunks: Sequence[int] | None = None, note: str = "", by: str = "user") -> PendingAction:
        assert_loop_thread()
        action = self.store.get_action(action_id)
        if action is None or action.run_id != run_id:
            raise AgentError("ACTION_NOT_FOUND", "no such pending action in this run")
        if action.status != "pending":
            raise AgentError("ACTION_RESOLVED", "this action was already decided")
        stored_hunks: tuple[int, ...] | None = None
        if action.kind is ActionKind.COMMAND and hunks is not None:
            raise AgentError("BAD_HUNKS", "hunks apply only to edits")
        if choice is DecisionChoice.APPROVE and hunks is not None:
            count = len(action.payload.get("hunks", []))
            values = [int(h) for h in hunks if isinstance(h, int) and not isinstance(h, bool)]
            if len(values) != len(hunks) or not values or len(set(values)) != len(values) \
                    or any(h < 0 or h >= count for h in values):
                raise AgentError("BAD_HUNKS", f"hunks must be a non-empty set of indexes from 0 to {count - 1}")
            stored_hunks = tuple(values)
        status = "approved" if choice is DecisionChoice.APPROVE else "rejected"
        if not self.store.resolve_action(action_id, status=status, decided_by=by,
                                         hunks=stored_hunks, note=note):
            raise AgentError("ACTION_RESOLVED", "this action was already decided")
        fut = self._futures.pop(action_id, None)
        if fut is not None and not fut.done():
            fut.set_result(Decision(action_id=action_id, choice=choice, hunks=stored_hunks, note=note, by=by))
        updated = self.store.get_action(action_id)
        assert updated is not None
        return updated

    def expire_run(self, run_id: str, *, by: str) -> list[str]:
        assert_loop_thread()
        expired: list[str] = []
        for action in self.store.pending_actions(run_id):
            if not self.store.resolve_action(action.id, status="rejected", decided_by=by):
                continue
            expired.append(action.id)
            fut = self._futures.pop(action.id, None)
            if fut is not None and not fut.done():
                fut.set_result(Decision(action_id=action.id, choice=DecisionChoice.REJECT, by=by))
        return expired
