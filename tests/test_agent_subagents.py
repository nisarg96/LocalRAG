import asyncio
import json
import time
from contextlib import asynccontextmanager

from localrag.agent.backend import BackendError
from localrag.agent.contracts import Budget, Role
from localrag.agent.sandbox import Workspace
from localrag.agent.subagents import ExplorerPool


class FakeSearch:
    def search_code(self, query, top_k=8):
        return "search hit"

    def find_symbol(self, name, kind="any", path="."):
        return f"definition of {name}"


class ScriptedBackend:
    """Replies are picked by the goal text in messages[1] ("Question: <goal>")."""

    def __init__(self, models):
        self.models = models

    async def complete(self, messages, *, max_tokens, temperature):
        goal = messages[1]["content"]
        key = next(k for k in self.models.scripts if k in goal)
        index = self.models.counts.get(key, 0)
        self.models.counts[key] = index + 1
        script = self.models.scripts[key]
        reply = script[min(index, len(script) - 1)]
        if isinstance(reply, BaseException):
            raise reply
        self.models.active += 1
        self.models.max_active = max(self.models.max_active, self.models.active)
        try:
            if self.models.delay:
                await asyncio.sleep(self.models.delay)
        finally:
            self.models.active -= 1
        return reply


class FakeModels:
    def __init__(self, scripts, *, delay=0.0):
        self.scripts = scripts
        self.delay = delay
        self.counts = {}
        self.active = 0
        self.max_active = 0
        self.backend = ScriptedBackend(self)

    @asynccontextmanager
    async def use(self, role, emit):
        assert role is Role.EXPLORER
        yield self.backend

    def count_tokens(self, text):
        return len(text) // 4 + 1

    async def restore(self):
        return None

    def describe(self):
        return {}


def final(text):
    return json.dumps({"final": f"SUMMARY: {text}\nFILES:\n- localrag/agent/x.py:1-4 — why"})


def tool(name, args):
    return json.dumps({"tool": name, "args": args})


def make_pool(tmp_path, models, *, cap=4, max_per_call=4, budget=None):
    return ExplorerPool(models, Workspace(tmp_path), FakeSearch(), semaphore=asyncio.Semaphore(cap),
                        budget=budget or Budget(), max_per_call=max_per_call)


async def test_explorers_return_findings_in_goal_order(tmp_path):
    models = FakeModels({"find routes": [final("routes answer")],
                         "find models": [final("models answer")],
                         "find config": [final("config answer")]})
    pool = make_pool(tmp_path, models)
    events = []

    async def emit(ev):
        events.append(ev)

    goals = ["find routes", "find models", "find config"]
    findings = await pool.run_explorers("run-1", goals, emit=emit, cancel=asyncio.Event())
    assert [f.goal for f in findings] == goals
    assert [f.agent_id for f in findings] == ["explorer-1", "explorer-2", "explorer-3"]
    assert all(f.ok for f in findings)
    assert findings[0].summary == "routes answer"
    assert findings[0].files[0].path == "localrag/agent/x.py"
    assert findings[0].files[0].lines == "1-4"


async def test_failing_explorer_does_not_fail_others(tmp_path):
    models = FakeModels({"find routes": [BackendError("BACKEND_ERROR", "boom")],
                         "find models": [final("models answer")]})
    pool = make_pool(tmp_path, models)

    async def emit(ev):
        return None

    findings = await pool.run_explorers("run-1", ["find routes", "find models"], emit=emit,
                                        cancel=asyncio.Event())
    assert findings[0].ok is False
    assert "BACKEND_ERROR" in findings[0].error
    assert findings[1].ok is True
    assert findings[1].summary == "models answer"


async def test_concurrency_respects_global_semaphore(tmp_path):
    goals = ["find alpha", "find beta", "find gamma", "find delta"]
    models = FakeModels({goal: [final(goal)] for goal in goals}, delay=0.02)
    pool = make_pool(tmp_path, models, cap=2)

    async def emit(ev):
        return None

    findings = await pool.run_explorers("run-1", goals, emit=emit, cancel=asyncio.Event())
    assert all(f.ok for f in findings)
    assert models.max_active <= 2
    assert models.max_active == 2


async def test_explorer_budget_stops_with_failed_finding(tmp_path):
    models = FakeModels({"find routes": [tool("find_symbol", {"name": "route"})]})
    pool = make_pool(tmp_path, models, budget=Budget(max_steps=2))

    async def emit(ev):
        return None

    findings = await pool.run_explorers("run-1", ["find routes"], emit=emit, cancel=asyncio.Event())
    assert findings[0].ok is False
    assert "max_steps" in findings[0].error
    assert findings[0].steps == 2


async def test_cancel_propagates_to_all_explorers(tmp_path):
    goals = ["find alpha", "find beta", "find gamma"]
    models = FakeModels({goal: [tool("find_symbol", {"name": "x"})] for goal in goals}, delay=0.05)
    pool = make_pool(tmp_path, models)
    cancel = asyncio.Event()
    stepped = []

    async def emit(ev):
        if ev["type"] == "step":
            stepped.append(ev)
            if len(stepped) == 1:
                cancel.set()

    started = time.monotonic()
    findings = await asyncio.wait_for(
        pool.run_explorers("run-1", goals, emit=emit, cancel=cancel), timeout=2)
    assert time.monotonic() - started < 2
    assert len(findings) == 3
    assert all(f.ok is False for f in findings)
    assert all("cancelled" in f.error for f in findings)


async def test_explorer_cannot_use_write_tools(tmp_path):
    edit = tool("propose_edit", {"path": "a.py", "blocks": [{"search": "", "replace": "x"}]})
    models = FakeModels({"find routes": [edit, edit]})
    pool = make_pool(tmp_path, models)

    async def emit(ev):
        return None

    findings = await pool.run_explorers("run-1", ["find routes"], emit=emit, cancel=asyncio.Event())
    assert findings[0].ok is False
    assert "protocol_failed" in findings[0].error
    assert (tmp_path / "a.py").exists() is False


async def test_events_tagged_with_agent_id(tmp_path):
    goals = ["find routes", "find models"]
    models = FakeModels({"find routes": [tool("find_symbol", {"name": "route"}), final("routes")],
                         "find models": [final("models")]})
    pool = make_pool(tmp_path, models)
    events = []

    async def emit(ev):
        events.append(ev)

    await pool.run_explorers("run-1", goals, emit=emit, cancel=asyncio.Event())
    explorer_events = [ev for ev in events if ev["type"] in
                       {"subagent_started", "subagent_finished", "step", "tool_call", "tool_result"}]
    assert explorer_events
    assert all(ev["agent_id"] in {"explorer-1", "explorer-2"} for ev in explorer_events)
    started = [ev for ev in events if ev["type"] == "subagent_started"]
    assert {ev["agent_id"] for ev in started} == {"explorer-1", "explorer-2"}
    tool_calls = [ev for ev in events if ev["type"] == "tool_call"]
    assert tool_calls and tool_calls[0]["agent_id"] == "explorer-1"
    assert tool_calls[0]["tool"] == "find_symbol"


async def test_goals_capped_at_max_per_call(tmp_path):
    goals = [f"find topic {n}" for n in range(6)]
    models = FakeModels({goal: [final(goal)] for goal in goals})
    pool = make_pool(tmp_path, models, max_per_call=4)

    async def emit(ev):
        return None

    findings = await pool.run_explorers("run-1", goals, emit=emit, cancel=asyncio.Event())
    assert [f.goal for f in findings] == goals[:4]
