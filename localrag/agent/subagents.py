"""Explorer subagents: read-only helpers that each answer one question about the project, in parallel.

ExplorerPool implements contracts.SubagentRunner. An explorer never raises: any failure, budget stop or
cancel becomes a Finding with ok=False. Only the parent task's own cancellation propagates.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from localrag.agent.backend import BackendError, collect
from localrag.agent.context import ContextBudget, ContextExhausted
from localrag.agent.contracts import (
    AgentError,
    Budget,
    CodeSearch,
    Emit,
    Finding,
    Mode,
    ModelProvider,
    Role,
    RunStore,
    make_event,
)
from localrag.agent.prompts import explorer_system_prompt, repair_message, tool_result_message
from localrag.agent.protocol import Final, ProtocolError, ToolCall, parse_action, parse_findings
from localrag.agent.sandbox import SandboxError, Workspace
from localrag.agent.tools import ToolError
from localrag.agent.toolset import allowed_tools, arg_models, execute_read_tool

_PREVIEW_CHARS = 200
_ERROR_CHARS = 300


class _Stop(Exception):
    """Internal: an explorer must stop early with this failure text."""


class ExplorerPool:  # implements contracts.SubagentRunner
    def __init__(self, models: ModelProvider, workspace: Workspace, search: CodeSearch, *,
                 semaphore: asyncio.Semaphore, budget: Budget, max_per_call: int = 4,
                 run_store: RunStore | None = None):
        self.models = models
        self.workspace = workspace
        self.search = search
        self.semaphore = semaphore
        self.budget = budget
        self.max_per_call = max(1, max_per_call)
        self.run_store = run_store
        self._numbers: dict[str, int] = {}

    async def run_explorers(self, run_id: str, goals: Sequence[str], *, emit: Emit,
                            cancel: asyncio.Event) -> list[Finding]:
        chosen = list(goals)[: self.max_per_call]
        if not chosen:
            return []
        first = self._numbers.get(run_id, 0)
        self._numbers[run_id] = first + len(chosen)
        ids = [f"explorer-{first + index + 1}" for index in range(len(chosen))]
        results = await asyncio.gather(
            *(self._explore(agent_id, goal, emit=emit, cancel=cancel) for agent_id, goal in zip(ids, chosen)),
            return_exceptions=True,
        )
        findings: list[Finding] = []
        for agent_id, goal, result in zip(ids, chosen, results):
            if isinstance(result, Finding):
                findings.append(result)
            elif isinstance(result, asyncio.CancelledError):
                findings.append(_failed(agent_id, goal, "cancelled", 0))
            elif isinstance(result, BaseException):
                findings.append(_failed(agent_id, goal, _describe(result), 0))
            else:  # pragma: no cover - _explore always returns a Finding
                findings.append(_failed(agent_id, goal, "no result", 0))
        return findings

    async def _explore(self, agent_id: str, goal: str, *, emit: Emit, cancel: asyncio.Event) -> Finding:
        try:
            async with self.semaphore:
                finding = await self._explore_in_slot(agent_id, goal, emit=emit, cancel=cancel)
        except asyncio.CancelledError:
            await _emit_finished(emit, agent_id, _failed(agent_id, goal, "cancelled", 0))
            raise
        await _emit_finished(emit, agent_id, finding)
        return finding

    async def _explore_in_slot(self, agent_id: str, goal: str, *, emit: Emit, cancel: asyncio.Event) -> Finding:
        child = asyncio.Event()
        watcher = asyncio.ensure_future(_mirror(cancel, child))
        counter = _Counter()
        try:
            if cancel.is_set():
                return _failed(agent_id, goal, "cancelled", 0)
            await emit(make_event("subagent_started", goal=goal, agent_id=agent_id))
            return await self._loop(agent_id, goal, emit=emit, child=child, counter=counter)
        except _Stop as stop:
            return _failed(agent_id, goal, str(stop), counter.value)
        except asyncio.CancelledError:
            raise
        except ContextExhausted:
            return _failed(agent_id, goal, "context_budget: the conversation no longer fits", counter.value)
        except BackendError as exc:
            return _failed(agent_id, goal, f"backend_error: {exc.code}: {exc.message}", counter.value)
        except AgentError as exc:
            return _failed(agent_id, goal, f"{exc.code}: {exc.message}", counter.value)
        except Exception as exc:  # noqa: BLE001 - an explorer never fails the others
            return _failed(agent_id, goal, _describe(exc), counter.value)
        finally:
            watcher.cancel()

    async def _loop(self, agent_id: str, goal: str, *, emit: Emit, child: asyncio.Event,
                    counter: _Counter) -> Finding:
        specs = allowed_tools(Mode.PLAN, Role.EXPLORER)
        models_arg = arg_models(specs)
        budget = ContextBudget(self.budget.context_tokens, self.models.count_tokens)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": explorer_system_prompt()},
            {"role": "user", "content": f"Question: {goal}"},
        ]
        loop = asyncio.get_running_loop()
        started = loop.time()
        repaired_last = False
        call_seq = 0
        while True:
            if child.is_set():
                raise _Stop("cancelled")
            if loop.time() - started > self.budget.max_seconds:
                raise _Stop(f"time_budget: stopped after {self.budget.max_seconds:g} seconds")
            if counter.value >= self.budget.max_steps:
                raise _Stop(f"max_steps reached ({self.budget.max_steps})")
            await emit(make_event("step", step=counter.value + 1, max_steps=self.budget.max_steps,
                                  agent_id=agent_id))
            messages, _elided = budget.fit(messages)
            async with self.models.use(Role.EXPLORER, emit) as backend:
                reply = await self._call(backend, messages, child)
            counter.value += 1
            messages.append({"role": "assistant", "content": reply})
            try:
                action = parse_action(reply, models_arg)
            except ProtocolError as exc:
                if repaired_last:
                    raise _Stop(f"protocol_failed: {exc}") from exc
                repaired_last = True
                await emit(make_event("repair", message=str(exc), agent_id=agent_id))
                messages.append(repair_message(str(exc)))
                continue
            repaired_last = False
            if isinstance(action, Final):
                return parse_findings(action.text, agent_id=agent_id, goal=goal, steps=counter.value)
            assert isinstance(action, ToolCall)
            call_seq += 1
            call_id = f"{agent_id}-{call_seq}"
            await emit(make_event("tool_call", call_id=call_id, tool=action.tool, args=action.args,
                                  agent_id=agent_id))
            ok, output = await self._run_tool(action)
            await emit(make_event("tool_result", call_id=call_id, tool=action.tool, ok=ok,
                                  preview=output[:_PREVIEW_CHARS], agent_id=agent_id))
            messages.append(tool_result_message(action.tool, output))

    async def _call(self, backend: Any, messages: list[dict[str, str]], child: asyncio.Event) -> str:
        """Run one model call, but give up as soon as the explorer is cancelled."""
        task = asyncio.ensure_future(collect(backend, messages, max_tokens=self.budget.max_tokens_per_reply,
                                             temperature=self.budget.temperature))
        waiter = asyncio.ensure_future(child.wait())
        try:
            done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            task.cancel()
            raise
        finally:
            waiter.cancel()
        if task in done:
            return task.result()
        task.cancel()
        raise _Stop("cancelled")

    async def _run_tool(self, action: ToolCall) -> tuple[bool, str]:
        try:
            output = await asyncio.to_thread(execute_read_tool, action.tool, action.args,
                                             self.workspace, self.search)
            return True, output
        except (ToolError, SandboxError) as exc:
            return False, f"ERROR: {exc}"


class _Counter:
    def __init__(self) -> None:
        self.value = 0


async def _mirror(cancel: asyncio.Event, child: asyncio.Event) -> None:
    await cancel.wait()
    child.set()


async def _emit_finished(emit: Emit, agent_id: str, finding: Finding) -> None:
    summary = finding.summary if finding.ok else (finding.error or "failed")
    await emit(make_event("subagent_finished", ok=finding.ok, summary=summary[:_ERROR_CHARS], agent_id=agent_id))


def _failed(agent_id: str, goal: str, error: str, steps: int) -> Finding:
    return Finding(agent_id=agent_id, goal=goal, ok=False, summary="", files=(), error=error[:_ERROR_CHARS],
                   steps=steps)


def _describe(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    return f"{type(exc).__name__}: {text}"[:_ERROR_CHARS]
