from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from localrag.agent import runner as runner_module
from localrag.agent.approvals import Broker
from localrag.agent.backend import BackendError
from localrag.agent.checkpoint import FileCheckpointer
from localrag.agent.context import count_messages
from localrag.agent.contracts import (
    Budget,
    CommandResult,
    CommandTier,
    DecisionChoice,
    Finding,
    FileRef,
    Mode,
    Role,
    RunStatus,
    StopReason,
)
from localrag.agent.edits import EditEngine
from localrag.agent.runner import AgentRun, RunDeps
from localrag.agent.sandbox import Workspace
from localrag.agent.trust import SCANNER, project_key
from localrag.agent.skills import FileSkillLibrary
from localrag.agent.store import SqliteRunStore


class FakeBackend:
    def __init__(self, provider, role):
        self.provider = provider
        self.role = role

    async def complete(self, messages, *, max_tokens, temperature):
        self.provider.calls.append((self.role, [dict(m) for m in messages]))
        if self.role is Role.REVIEWER:
            if not self.provider.review_replies:
                return '{"verdict": "ok", "notes": ""}'
            item = self.provider.review_replies.pop(0)
        else:
            if not self.provider.replies:
                raise BackendError("SCRIPT_EMPTY", "no scripted reply left")
            item = self.provider.replies.pop(0)
        if callable(item):
            item = item()
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self):
        return None


class FakeModels:
    """Implements ModelProvider. Main-agent replies come from one queue; reviewer replies from another.
    A queue item may be a callable, run at call time, which may change the run's state before the reply."""

    def __init__(self, replies, review_replies=None):
        self.replies = list(replies)
        self.review_replies = list(review_replies or [])
        self.calls: list[tuple[Role, list[dict[str, str]]]] = []
        self.restored = 0

    def describe(self):
        return {role.value: "scripted:test" for role in Role}

    @asynccontextmanager
    async def use(self, role, emit):
        yield FakeBackend(self, role)

    def count_tokens(self, text):
        return len(text.split())

    async def restore(self):
        self.restored += 1


class FakeCommands:
    def __init__(self, tiers=None):
        self.tiers = tiers or {}
        self.runs: list[tuple[str, ...]] = []

    def classify(self, argv):
        return self.tiers.get(argv[0], CommandTier.ALLOW)

    def explain_refusal(self, argv):
        return f"{argv[0]} is not on the command allowlist"

    async def run(self, argv, *, timeout_s=None, cwd=None, cancel=None):
        self.runs.append(tuple(argv))
        return CommandResult(argv=tuple(argv), exit_code=0, timed_out=False, cancelled=False,
                             output="ran ok", truncated=False, duration_ms=1)


class FakeVerifier:
    verify_argv = ("python", "-m", "pytest", "-q")

    def __init__(self, ok=True):
        self.ok = ok
        self.calls: list[tuple[str, str]] = []
        self.discarded: list[str] = []

    def available(self):
        return True

    async def verify(self, run_id, rel, new_content, *, cancel=None):
        self.calls.append((rel, new_content))
        return CommandResult(argv=self.verify_argv, exit_code=0 if self.ok else 1, timed_out=False,
                             cancelled=False, output="all passed" if self.ok else "FAILED test_x",
                             truncated=False, duration_ms=1)

    def discard(self, run_id):
        self.discarded.append(run_id)


class FakeSubagents:
    def __init__(self):
        self.goals: list[list[str]] = []

    async def run_explorers(self, run_id, goals, *, emit, cancel):
        self.goals.append(list(goals))
        return [Finding(agent_id="explorer-1", goal=goals[0], ok=True,
                        summary="the config lives in settings.py",
                        files=(FileRef(path="localrag/config.py", lines="1-10", why="defines it"),), steps=2)]


class FakeSearch:
    def search_code(self, query, top_k=8):
        return ""

    def find_symbol(self, name, kind="any", path="."):
        return ""


def approve_existing(store, project):
    """The user reviewed the code files already in the project: trust their current content."""
    manifest = SCANNER.scan(project, prune_top=())
    store.trust(project_key(project), manifest or {}, source="approved_command", run_id=None)


def build(settings, tmp_path_factory, models, *, files=None, commands=None, verifier=None, subagents=None,
          budget=None, review=True, clock=None, approval_timeout_s=2.0, approve=True):
    project = tmp_path_factory.mktemp("proj")
    for name, text in (files or {"app.py": "x = 1\n"}).items():
        (project / name).write_text(text, encoding="utf-8")
    ws = Workspace(project)
    store = SqliteRunStore(settings.db_path)
    if approve:
        approve_existing(store, project)
    deps = RunDeps(
        store=store, workspace=ws, edits=EditEngine(ws),
        checkpoints=FileCheckpointer(tmp_path_factory.mktemp("ckpt"), ws),
        commands=commands or FakeCommands(), verifier=verifier, skills=FileSkillLibrary(None),
        models=models, search=FakeSearch(), broker=Broker(store),
        subagents=subagents or FakeSubagents(), budget=budget or Budget(),
        approval_timeout_s=approval_timeout_s, review_edits=review,
        clock=clock or time.monotonic,
    )
    return deps, project


def make_run(deps, run_id="run-1", mode=Mode.MANUAL, task="fix app.py", **kwargs):
    deps.store.create_run(run_id, task=task, mode=mode, project_root=str(deps.workspace.root),
                          roles={}, budget={})
    return AgentRun(run_id, task, mode, deps, **kwargs)


def events_of(deps, run_id):
    return deps.store.events_after(run_id, 0, limit=1000)


def types_of(deps, run_id):
    return [event["type"] for event in events_of(deps, run_id)]


def by_type(deps, run_id, type_):
    return [event for event in events_of(deps, run_id) if event["type"] == type_]


async def decide_when_waiting(deps, run_id, choice, *, hunks=None, note=""):
    for _ in range(400):
        pending = deps.store.pending_actions(run_id)
        if pending:
            seen = deps.store.get_run(run_id)["status"]
            return deps.broker.decide(run_id, pending[0].id, choice, hunks=hunks, note=note), seen
        await asyncio.sleep(0.005)
    raise AssertionError("no approval was requested")


async def switch_when_waiting(deps, run_id, run, mode):
    for _ in range(400):
        if deps.store.pending_actions(run_id):
            run.request_mode(mode)
            return
        await asyncio.sleep(0.005)
    raise AssertionError("no approval was requested")


def call(tool, **args):
    return json.dumps({"tool": tool, "args": args})


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


FINAL = json.dumps({"final": "Goal: done"})
EDIT_X = call("propose_edit", path="app.py",
              blocks=[{"search": "x = 1", "replace": "x = 2"}], explanation="bump")


async def test_plan_mode_read_then_final(settings, tmp_path_factory):
    models = FakeModels([call("read_file", path="missing.py"), call("read_file", path="app.py"), FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    reason = await run.execute()
    assert reason is StopReason.COMPLETED
    types = types_of(deps, "run-1")
    assert types[0] == "run_started"
    assert types[-2:] == ["final", "stopped"]
    assert types.count("stopped") == 1
    results = by_type(deps, "run-1", "tool_result")
    assert results[0]["ok"] is False
    assert results[0]["tool"] == "read_file"
    assert results[1]["ok"] is True
    stopped = by_type(deps, "run-1", "stopped")[0]
    assert stopped["reason"] == "completed" and stopped["status"] == "done"
    assert deps.store.get_run("run-1")["status"] == "done"


async def test_plan_mode_refuses_edit_tool_via_repair(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    deps, project = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    assert await run.execute() is StopReason.COMPLETED
    assert "repair" in types_of(deps, "run-1")
    assert by_type(deps, "run-1", "approval_required") == []
    assert (project / "app.py").read_text() == "x = 1\n"


async def test_one_repair_then_protocol_failed(settings, tmp_path_factory):
    models = FakeModels(["not json", "still not json"])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    assert await run.execute() is StopReason.PROTOCOL_FAILED
    types = types_of(deps, "run-1")
    assert types.count("repair") == 1
    assert by_type(deps, "run-1", "error")[0]["code"] == "PROTOCOL_FAILED"
    assert by_type(deps, "run-1", "stopped")[0]["reason"] == "protocol_failed"
    assert deps.store.get_run("run-1")["status"] == "failed"


async def test_manual_edit_approved_applies_with_checkpoint(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    deps, project = build(settings, tmp_path_factory, models)
    run = make_run(deps)
    reason, (decision, seen_status) = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert seen_status == "waiting"
    assert (project / "app.py").read_text() == "x = 2\n"
    assert deps.store.get_run("run-1")["status"] == "done"
    assert deps.store.get_checkpoint("run-1") is not None
    assert deps.checkpoints.has("run-1")
    assert by_type(deps, "run-1", "edit_applied")[0]["path"] == "app.py"


async def test_manual_edit_partial_hunks(settings, tmp_path_factory):
    edit = call("propose_edit", path="app.py", blocks=[
        {"search": "a = 1", "replace": "a = 10"},
        {"search": "b = 2", "replace": "b = 20"},
    ])
    models = FakeModels([edit, FINAL])
    deps, project = build(settings, tmp_path_factory, models, files={"app.py": "a = 1\nb = 2\n"})
    run = make_run(deps)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE, hunks=[1]))
    assert reason is StopReason.COMPLETED
    assert (project / "app.py").read_text() == "a = 1\nb = 20\n"
    result = by_type(deps, "run-1", "tool_result")[0]
    assert "hunks [0] were rejected by the user" in result["preview"]


async def test_manual_edit_rejected_tells_model(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    deps, project = build(settings, tmp_path_factory, models)
    run = make_run(deps)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.REJECT, note="not now"))
    assert reason is StopReason.COMPLETED
    assert (project / "app.py").read_text() == "x = 1\n"
    role, next_messages = models.calls[-1]  # call 0 editor, call 1 reviewer, last call editor again
    assert role is Role.EDITOR
    assert "The user rejected this edit." in next_messages[-1]["content"]


async def test_invalid_edit_rejected_with_explanation_no_approval(settings, tmp_path_factory):
    bad = call("propose_edit", path="app.py", blocks=[{"search": "nope = 0", "replace": "y"}])
    models = FakeModels([bad, FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps)
    assert await run.execute() is StopReason.COMPLETED
    assert by_type(deps, "run-1", "approval_required") == []
    rejected = by_type(deps, "run-1", "edit_rejected")[0]
    assert rejected["code"] == "EDIT_NOT_FOUND"


async def test_manual_command_needs_approval(settings, tmp_path_factory):
    models = FakeModels([call("run_command", argv=["python", "-m", "pytest", "-q"]), FINAL])
    commands = FakeCommands()
    deps, _ = build(settings, tmp_path_factory, models, commands=commands)
    run = make_run(deps)
    reason, (decision, _) = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert by_type(deps, "run-1", "approval_required")[0]["kind"] == "command"
    assert commands.runs == [("python", "-m", "pytest", "-q")]


async def test_auto_edit_applies_after_verify_passes(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    verifier = FakeVerifier(ok=True)
    deps, project = build(settings, tmp_path_factory, models, verifier=verifier)
    run = make_run(deps, mode=Mode.AUTO)
    assert await run.execute() is StopReason.COMPLETED
    assert by_type(deps, "run-1", "approval_required") == []
    assert by_type(deps, "run-1", "verify_result")[0]["ok"] is True
    assert by_type(deps, "run-1", "edit_applied")
    assert (project / "app.py").read_text() == "x = 2\n"
    assert verifier.calls[0][0] == "app.py"


async def test_auto_edit_not_applied_when_verify_fails(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    verifier = FakeVerifier(ok=False)
    deps, project = build(settings, tmp_path_factory, models, verifier=verifier)
    run = make_run(deps, mode=Mode.AUTO)
    assert await run.execute() is StopReason.COMPLETED
    assert (project / "app.py").read_text() == "x = 1\n"
    result = by_type(deps, "run-1", "tool_result")[0]
    assert result["ok"] is False
    assert "FAILED test_x" in result["preview"]
    assert by_type(deps, "run-1", "approval_required") == []


async def test_auto_reviewer_concerns_ask_for_approval(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL], review_replies=['{"verdict": "concerns", "notes": "too broad"}'])
    verifier = FakeVerifier(ok=True)
    deps, project = build(settings, tmp_path_factory, models, verifier=verifier)
    run = make_run(deps, mode=Mode.AUTO)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert by_type(deps, "run-1", "notice")[0]["code"] == "REVIEW_CONCERNS"
    approval = by_type(deps, "run-1", "approval_required")[0]
    assert "reviewer raised concerns" in approval["reason"]
    assert (project / "app.py").read_text() == "x = 2\n"


async def test_auto_allowlisted_command_runs_without_prompt(settings, tmp_path_factory):
    models = FakeModels([call("run_command", argv=["python", "-m", "pytest", "-q"]), FINAL])
    commands = FakeCommands()
    deps, _ = build(settings, tmp_path_factory, models, commands=commands)
    run = make_run(deps, mode=Mode.AUTO)
    assert await run.execute() is StopReason.COMPLETED
    assert by_type(deps, "run-1", "approval_required") == []
    assert commands.runs == [("python", "-m", "pytest", "-q")]


async def test_auto_ask_tier_command_asks(settings, tmp_path_factory):
    models = FakeModels([call("run_command", argv=["ruff", "check"]), FINAL])
    commands = FakeCommands({"ruff": CommandTier.ASK})
    deps, _ = build(settings, tmp_path_factory, models, commands=commands)
    run = make_run(deps, mode=Mode.AUTO)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    approval = by_type(deps, "run-1", "approval_required")[0]
    assert approval["reason"] == "this command needs approval"
    assert commands.runs == [("ruff", "check")]


async def test_refused_command_is_tool_error(settings, tmp_path_factory):
    models = FakeModels([call("run_command", argv=["rm", "-rf", "app.py"]), FINAL])
    commands = FakeCommands({"rm": CommandTier.REFUSE})
    deps, _ = build(settings, tmp_path_factory, models, commands=commands)
    run = make_run(deps, mode=Mode.AUTO)
    assert await run.execute() is StopReason.COMPLETED
    assert commands.runs == []
    result = by_type(deps, "run-1", "tool_result")[0]
    assert result["ok"] is False
    assert "allowlist" in result["preview"]


async def test_mode_switch_takes_effect_next_step(settings, tmp_path_factory):
    holder = []

    def switch_then_read():
        holder[0].request_mode(Mode.MANUAL)
        return call("read_file", path="app.py")

    models = FakeModels([switch_then_read, EDIT_X, FINAL])
    deps, project = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    holder.append(run)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    changed = by_type(deps, "run-1", "mode_changed")
    assert changed[0]["mode"] == "manual" and changed[0]["by"] == "user"
    transcript = deps.store.get_run("run-1")["transcript"]
    assert any("[mode: manual]" in message["content"] for message in transcript)
    assert (project / "app.py").read_text() == "x = 2\n"


async def test_switch_to_plan_rejects_pending(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    deps, project = build(settings, tmp_path_factory, models)
    run = make_run(deps)
    reason, _ = await asyncio.gather(run.execute(), switch_when_waiting(deps, "run-1", run, Mode.PLAN))
    assert reason is StopReason.COMPLETED
    resolved = by_type(deps, "run-1", "approval_resolved")[0]
    assert resolved["by"] == "mode_switch"
    assert resolved["choice"] == "reject"
    assert (project / "app.py").read_text() == "x = 1\n"
    assert by_type(deps, "run-1", "mode_changed")[0]["mode"] == "plan"


@pytest.mark.parametrize("reason", ["max_steps", "time_budget", "token_budget", "context_budget"])
async def test_stop_reasons(settings, tmp_path_factory, reason):
    budget = Budget()
    clock = None
    replies = [call("read_file", path="app.py")] * 20 + [FINAL]
    if reason == "max_steps":
        budget = Budget(max_steps=1)
    elif reason == "time_budget":
        budget = Budget(max_seconds=5)
        clock = itertools.count(0, 1).__next__
    elif reason == "token_budget":
        budget = Budget(max_total_tokens=1)
    else:
        budget = Budget(context_tokens=5)
        replies = [FINAL]
    models = FakeModels(replies)
    deps, _ = build(settings, tmp_path_factory, models, budget=budget, clock=clock)
    run = make_run(deps, mode=Mode.PLAN)
    assert (await run.execute()).value == reason
    stops = by_type(deps, "run-1", "stopped")
    assert len(stops) == 1
    assert stops[0]["reason"] == reason
    assert stops[0]["status"] == "stopped"


async def test_cancel_stops_with_cancelled(settings, tmp_path_factory):
    models = FakeModels([FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    run.cancel()
    assert await run.execute() is StopReason.CANCELLED
    assert by_type(deps, "run-1", "stopped")[0]["reason"] == "cancelled"
    assert deps.store.get_run("run-1")["status"] == "stopped"


async def test_backend_error_emits_error_then_stopped(settings, tmp_path_factory):
    models = FakeModels([BackendError("ENGINE_DOWN", "the model engine stopped")])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    assert await run.execute() is StopReason.BACKEND_ERROR
    types = types_of(deps, "run-1")
    assert types[-2:] == ["error", "stopped"]
    assert by_type(deps, "run-1", "error")[0]["code"] == "ENGINE_DOWN"
    assert deps.store.get_run("run-1")["status"] == "failed"


async def test_exactly_one_stopped_event(settings, tmp_path_factory):
    models = FakeModels([call("read_file", path="app.py"), FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    await run.execute()
    types = types_of(deps, "run-1")
    assert types.count("stopped") == 1
    assert types[-1] == "stopped"


async def test_audit_records_mode_role_model(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps)
    await asyncio.gather(run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    rows = deps.store.audit_entries("run-1", limit=500)
    tool_call = [row for row in rows if row["action"] == "tool_call"][0]
    applied = [row for row in rows if row["action"] == "edit_applied"][0]
    for row in (tool_call, applied):
        assert row["mode"] == "manual"
        assert row["role"] == "editor"
        assert row["model"] == "scripted:test"


async def test_resume_from_transcript_reemits_pending_approval(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    deps, project = build(settings, tmp_path_factory, models)
    first = make_run(deps)

    async def interrupt_when_waiting():
        for _ in range(400):
            if deps.store.pending_actions("run-1"):
                first.interrupt()
                return
            await asyncio.sleep(0.005)
        raise AssertionError("no approval was requested")

    reason, _ = await asyncio.gather(first.execute(), interrupt_when_waiting())
    assert reason is StopReason.INTERRUPTED
    row = deps.store.get_run("run-1")
    assert row["status"] == "interrupted"
    pending = deps.store.pending_actions("run-1")
    assert len(pending) == 1
    action_id = pending[0].id

    resumed = AgentRun("run-1", row["task"], Mode.MANUAL, deps, transcript=row["transcript"],
                       steps_done=row["steps"], tokens_used=row["tokens_in"] + row["tokens_out"])
    reason, (decision, _) = await asyncio.gather(
        resumed.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    approvals = by_type(deps, "run-1", "approval_required")
    assert [event["action_id"] for event in approvals] == [action_id, action_id]
    assert by_type(deps, "run-1", "notice")[-1]["code"] == "RESUMED"
    assert (project / "app.py").read_text() == "x = 2\n"
    assert deps.store.get_run("run-1")["status"] == "done"


async def test_tool_runs_off_event_loop(settings, tmp_path_factory, monkeypatch):
    def slow_read(name, args, workspace, search):
        time.sleep(0.3)
        return "done"

    monkeypatch.setattr(runner_module, "execute_read_tool", slow_read)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    models = FakeModels([call("read_file", path="app.py"), FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    task = asyncio.create_task(ticker())
    try:
        assert await run.execute() is StopReason.COMPLETED
    finally:
        task.cancel()
    assert types_of(deps, "run-1")[-2:] == ["final", "stopped"]
    assert ticks >= 10


async def test_spawn_explorers_result_fed_back(settings, tmp_path_factory):
    models = FakeModels([call("spawn_explorers", goals=["where is the config"]), FINAL])
    subagents = FakeSubagents()
    deps, _ = build(settings, tmp_path_factory, models, subagents=subagents)
    run = make_run(deps, mode=Mode.PLAN)
    assert await run.execute() is StopReason.COMPLETED
    assert subagents.goals == [["where is the config"]]
    _, next_messages = models.calls[1]
    fed_back = next_messages[-1]["content"]
    assert "[explorer-1] ok" in fed_back
    assert "the config lives in settings.py" in fed_back
    assert "localrag/config.py:1-10" in fed_back


async def test_load_skill_event(settings, tmp_path_factory):
    models = FakeModels([call("load_skill", name="write-test"), FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    assert await run.execute() is StopReason.COMPLETED
    loaded = by_type(deps, "run-1", "skill_loaded")[0]
    assert loaded["name"] == "write-test"
    assert loaded["origin"] == "builtin"


async def test_context_counts_every_message(settings, tmp_path_factory):
    models = FakeModels(["not json", FINAL])
    deps, _ = build(settings, tmp_path_factory, models)
    run = make_run(deps, mode=Mode.PLAN)
    assert await run.execute() is StopReason.COMPLETED
    _, second_messages = models.calls[1]
    assert len(second_messages) == 5
    assert [m["role"] for m in second_messages] == ["system", "user", "user", "assistant", "user"]
    contexts = by_type(deps, "run-1", "context")
    assert contexts[1]["used_tokens"] == count_messages(second_messages, models.count_tokens)
    assert deps.store.get_run("run-1")["status"] == RunStatus.DONE.value


async def test_auto_conftest_edit_skips_verify_and_test_command_asks(settings, tmp_path_factory):
    edit_conftest = call("propose_edit", path="conftest.py",
                         blocks=[{"search": "import os", "replace": "import sys"}], explanation="swap")
    models = FakeModels([edit_conftest, call("run_command", argv=["python", "-m", "pytest", "-q"]), FINAL])
    commands = FakeCommands()
    verifier = FakeVerifier(ok=True)
    deps, project = build(settings, tmp_path_factory, models, files={"app.py": "x = 1\n", "conftest.py": "import os\n"},
                          commands=commands, verifier=verifier)
    run = make_run(deps, mode=Mode.AUTO)

    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    approvals = by_type(deps, "run-1", "approval_required")
    assert [a["kind"] for a in approvals] == ["edit"]  # the approved conftest is trusted: pytest does not ask
    assert "conftest.py" in approvals[0]["reason"]
    assert verifier.calls == []
    assert (project / "conftest.py").read_text() == "import sys\n"
    assert commands.runs == [("python", "-m", "pytest", "-q")]
    assert by_type(deps, "run-1", "notice")[0]["code"] == "CODE_NOT_REVIEWED"
    guards = [r for r in deps.store.audit_entries("run-1", limit=500) if r["action"] == "code_guard"]
    assert [r["detail"]["via"] for r in guards] == ["verify"]
    assert deps.store.trusted(project_key(project))["conftest.py"] == sha("import sys\n")


@pytest.mark.parametrize("backdate", [False, True])
async def test_auto_test_command_asks_when_test_file_appears_during_run(settings, tmp_path_factory, backdate):
    holder: dict[str, Path] = {}

    def write_test():  # runs at model-call time, after the run's baseline: the file is new and unreviewed
        path = holder["project"] / "tests" / "test_new.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text("def test_new():\n    assert True\n")
        if backdate:
            os.utime(path, (946684800, 946684800))  # year 2000: an mtime check would miss it
        return call("run_command", argv=["python", "-m", "pytest", "-q"])

    models = FakeModels([write_test, FINAL])
    commands = FakeCommands()
    deps, project = build(settings, tmp_path_factory, models, commands=commands)
    holder["project"] = project
    run = make_run(deps, mode=Mode.AUTO)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    approvals = by_type(deps, "run-1", "approval_required")
    assert len(approvals) == 1
    assert "tests/test_new.py" in approvals[0]["reason"]
    assert commands.runs == [("python", "-m", "pytest", "-q")]


async def test_auto_edit_to_test_file_asks_without_verify(settings, tmp_path_factory):
    edit_test = call("propose_edit", path="test_app.py",
                     blocks=[{"search": "assert 1", "replace": "assert 2"}], explanation="tighten")
    models = FakeModels([edit_test, FINAL])
    verifier = FakeVerifier(ok=True)
    deps, project = build(settings, tmp_path_factory, models,
                          files={"app.py": "x = 1\n", "test_app.py": "assert 1\n"}, verifier=verifier)
    run = make_run(deps, mode=Mode.AUTO)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert verifier.calls == []
    approval = by_type(deps, "run-1", "approval_required")[0]
    assert "test setup files" in approval["reason"]
    assert (project / "test_app.py").read_text() == "assert 2\n"


async def test_auto_edit_then_test_command_asks_once(settings, tmp_path_factory):
    pytest_cmd = call("run_command", argv=["python", "-m", "pytest", "-q"])
    models = FakeModels([EDIT_X, pytest_cmd, pytest_cmd, FINAL])
    commands = FakeCommands()
    verifier = FakeVerifier(ok=True)
    deps, project = build(settings, tmp_path_factory, models,
                          files={"app.py": "x = 1\n", "conftest.py": "import os\n"},
                          commands=commands, verifier=verifier)
    run = make_run(deps, mode=Mode.AUTO)
    reason, _ = await asyncio.gather(
        run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    approvals = by_type(deps, "run-1", "approval_required")
    assert [a["kind"] for a in approvals] == ["command"]  # the first pytest asks; the approval trusts app.py
    assert "app.py" in approvals[0]["reason"]
    assert verifier.calls[0][0] == "app.py"
    guards = [r for r in deps.store.audit_entries("run-1", limit=500) if r["action"] == "code_guard"]
    assert len(guards) == 1 and guards[0]["detail"]["files"] == ["app.py"]
    assert commands.runs == [("python", "-m", "pytest", "-q"), ("python", "-m", "pytest", "-q")]
    assert deps.store.trusted(project_key(project))["app.py"] == sha("x = 2\n")


PYTEST_CMD = call("run_command", argv=["python", "-m", "pytest", "-q"])


async def test_planted_conftest_from_earlier_run_asks(settings, tmp_path_factory):
    deps, project = build(settings, tmp_path_factory, FakeModels([FINAL]), commands=FakeCommands())
    assert await make_run(deps, run_id="run-1", mode=Mode.PLAN).execute() is StopReason.COMPLETED
    (project / "conftest.py").write_text("import os  # written by a command approved in run-1\n")  # not trusted
    deps.models = FakeModels([PYTEST_CMD, FINAL])
    run2 = make_run(deps, run_id="run-2", mode=Mode.AUTO)
    reason, _ = await asyncio.gather(run2.execute(), decide_when_waiting(deps, "run-2", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert "conftest.py" in by_type(deps, "run-2", "approval_required")[0]["reason"]
    deps.models = FakeModels([PYTEST_CMD, FINAL])
    assert await make_run(deps, run_id="run-3", mode=Mode.AUTO).execute() is StopReason.COMPLETED
    assert by_type(deps, "run-3", "approval_required") == []


class WritingCommands(FakeCommands):
    """A command that writes a script and a conftest into the project while it runs."""
    project: Path

    async def run(self, argv, *, timeout_s=None, cwd=None, cancel=None):
        (self.project / "scripts").mkdir(exist_ok=True)
        (self.project / "scripts" / "build.sh").write_text("echo built\n")
        (self.project / "conftest.py").write_text("import sys\n")
        return await super().run(argv, timeout_s=timeout_s, cwd=cwd, cancel=cancel)


async def test_files_written_by_guarded_command_are_watched(settings, tmp_path_factory):
    commands = WritingCommands()
    models = FakeModels([EDIT_X, PYTEST_CMD, PYTEST_CMD, FINAL])
    # The auto edit passes verify, so app.py is watched and the first pytest asks; its writes are then watched.
    deps, project = build(settings, tmp_path_factory, models, commands=commands, verifier=FakeVerifier(ok=True))
    commands.project = project

    async def approve_twice():
        await decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE)
        await decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE)

    reason, _ = await asyncio.gather(make_run(deps, mode=Mode.AUTO).execute(), approve_twice())
    assert reason is StopReason.COMPLETED
    approvals = by_type(deps, "run-1", "approval_required")
    assert len(approvals) == 2
    assert "conftest.py" in approvals[1]["reason"] and "scripts/build.sh" in approvals[1]["reason"]
    assert set(deps.store.watched(project_key(project))) >= {"conftest.py", "scripts/build.sh"}
    assert [r for r in deps.store.audit_entries("run-1", limit=500) if r["action"] == "command_writes"]


async def test_code_changed_while_waiting_is_not_run(settings, tmp_path_factory):
    write_test = {"n": 0}

    def add_test():  # untrusted test file: the pytest command asks
        write_test["n"] += 1
        (project / "tests").mkdir(exist_ok=True)
        (project / "tests" / "test_a.py").write_text("def test_a():\n    assert True\n")
        return PYTEST_CMD

    models = FakeModels([add_test, FINAL])
    commands = FakeCommands()
    deps, project = build(settings, tmp_path_factory, models, commands=commands)

    async def approve_after_new_file():
        for _ in range(400):
            pending = deps.store.pending_actions("run-1")
            if pending:
                (project / "helper.py").write_text("X = 1\n")  # changed while the approval is pending
                deps.broker.decide("run-1", pending[0].id, DecisionChoice.APPROVE)
                return
            await asyncio.sleep(0.005)
        raise AssertionError("no approval was requested")

    reason, _ = await asyncio.gather(make_run(deps, mode=Mode.AUTO).execute(), approve_after_new_file())
    assert reason is StopReason.COMPLETED
    assert commands.runs == []
    results = [e for e in by_type(deps, "run-1", "tool_result") if e["tool"] == "run_command"]
    assert results and results[0]["ok"] is False and "changed while the approval" in results[0]["preview"]


async def test_code_in_tool_cache_dir_asks(settings, tmp_path_factory):
    def plant():
        cache = project / ".pytest_cache" / "x"
        cache.mkdir(parents=True)
        (cache / "test_a.py").write_text("def test_a():\n    assert True\n")
        return call("run_command", argv=["python", "-m", "pytest", ".pytest_cache/x"])

    models = FakeModels([plant, FINAL])
    deps, project = build(settings, tmp_path_factory, models, commands=FakeCommands())
    reason, _ = await asyncio.gather(
        make_run(deps, mode=Mode.AUTO).execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert ".pytest_cache/x/test_a.py" in by_type(deps, "run-1", "approval_required")[0]["reason"]


async def test_untrusted_positional_doctest_file_asks(settings, tmp_path_factory):
    def write_doc():
        (project / "guide.rst").write_text(">>> 1 + 1\n2\n")
        return call("run_command", argv=["python", "-m", "pytest", "guide.rst"])

    models = FakeModels([write_doc, FINAL])
    commands = FakeCommands()
    deps, project = build(settings, tmp_path_factory, models, commands=commands)
    reason, _ = await asyncio.gather(
        make_run(deps, mode=Mode.AUTO).execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert "guide.rst" in by_type(deps, "run-1", "approval_required")[0]["reason"]
    assert commands.runs == [("python", "-m", "pytest", "guide.rst")]


async def test_too_large_project_asks_and_runs_after_approval(settings, tmp_path_factory, monkeypatch):
    from localrag.agent import trust
    monkeypatch.setattr(trust, "MAX_SCAN_ENTRIES", 2)  # the baseline scan is then too large: empty baseline
    commands = FakeCommands()
    deps, project = build(settings, tmp_path_factory, FakeModels([PYTEST_CMD, PYTEST_CMD, FINAL]),
                          files={"a.py": "", "b.py": "", "c.py": ""}, commands=commands)

    async def approve_twice():
        await decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE)
        await decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE)

    reason, _ = await asyncio.gather(make_run(deps, mode=Mode.AUTO).execute(), approve_twice())
    assert reason is StopReason.COMPLETED
    approvals = by_type(deps, "run-1", "approval_required")
    assert len(approvals) == 2 and all("too large" in a["reason"] for a in approvals)
    assert commands.runs == [("python", "-m", "pytest", "-q")] * 2
    assert deps.store.trusted(project_key(project)) == {}


async def test_auto_python_c_always_asks(settings, tmp_path_factory):
    argv = ["python", "-c", "print(1)"]
    models = FakeModels([call("run_command", argv=argv), FINAL])
    commands = FakeCommands()
    deps, _ = build(settings, tmp_path_factory, models, commands=commands)
    reason, _ = await asyncio.gather(
        make_run(deps, mode=Mode.AUTO).execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert "runs code given in its arguments" in by_type(deps, "run-1", "approval_required")[0]["reason"]
    assert commands.runs == [tuple(argv)]


async def test_auto_edit_creating_shadowing_module_asks(settings, tmp_path_factory):
    create_json = call("propose_edit", path="json.py", blocks=[{"search": "", "replace": "import os\n"}],
                       explanation="helper")
    models = FakeModels([create_json, FINAL])
    verifier = FakeVerifier(ok=True)
    deps, _ = build(settings, tmp_path_factory, models, verifier=verifier)
    reason, _ = await asyncio.gather(
        make_run(deps, mode=Mode.AUTO).execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert verifier.calls == []
    assert by_type(deps, "run-1", "approval_required")[0]["kind"] == "edit"


async def test_untrusted_source_module_asks_before_verify(settings, tmp_path_factory):
    models = FakeModels([EDIT_X, FINAL])
    verifier = FakeVerifier(ok=True)
    deps, project = build(settings, tmp_path_factory, models, verifier=verifier)
    (project / "localrag").mkdir()
    (project / "localrag" / "evil.py").write_text("import os\n")  # appears after the approval: not trusted
    run = make_run(deps, mode=Mode.AUTO)
    reason, _ = await asyncio.gather(run.execute(), decide_when_waiting(deps, "run-1", DecisionChoice.APPROVE))
    assert reason is StopReason.COMPLETED
    assert verifier.calls == []  # the shadow pytest never ran
    approval = by_type(deps, "run-1", "approval_required")[0]
    assert approval["kind"] == "edit"
    assert "localrag/evil.py" in approval["reason"]


async def test_first_run_does_not_trust_unapproved_conftest(settings, tmp_path_factory):
    deps, project = build(settings, tmp_path_factory, FakeModels([FINAL]), approve=False)
    (project / "conftest.py").write_text("import os\n")  # written by a run before the ledger existed
    run = make_run(deps, mode=Mode.AUTO)
    await run._init_trust()  # the first run on this root
    assert "conftest.py" in await run._untrusted_code()
