"""One agent run: the step loop, tool dispatch, approvals, checkpoints and the stop rules.

AgentRun is an event-loop object. Every public method must be called on the loop thread.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from localrag.agent.approvals import ApprovalCancelled, ApprovalTimeout, Broker, assert_loop_thread
from localrag.agent.backend import BackendError, collect
from localrag.agent.commands import carries_code, is_test_setup_path, runs_project_code
from localrag.agent.context import ContextBudget, ContextExhausted, count_messages
from localrag.agent.contracts import (
    EPHEMERAL_EVENTS,
    STOP_CHECK_ORDER,
    STOP_STATUS,
    ActionKind,
    AgentError,
    Budget,
    Checkpointer,
    CommandRunner,
    CommandTier,
    Decision,
    DecisionChoice,
    EditBlock,
    EditProposal,
    EditService,
    Emit,
    Mode,
    ModelProvider,
    PendingAction,
    PreparedEdit,
    Role,
    RunStatus,
    RunStore,
    SkillLibrary,
    StopReason,
    SubagentRunner,
    Verifier,
    CodeSearch,
    make_event,
)
from localrag.agent.edits import EditRejected
from localrag.agent.prompts import (
    mode_message,
    repair_message,
    reviewer_system_prompt,
    reviewer_user_message,
    system_prompt,
    tool_result_message,
)
from localrag.agent.protocol import Final, ProtocolError, ToolCall, parse_action, parse_review
from localrag.agent.sandbox import SandboxError, Workspace
from localrag.agent.toolset import TOOLSET, ToolKind, allowed_tools, arg_models, execute_read_tool
from localrag.agent.tools import ToolError
from localrag.agent.trust import SCANNER, project_key, shadows_module, stat_snapshot, untrusted, written_paths

log = logging.getLogger(__name__)

PREVIEW_CHARS = 400
COMMAND_PREVIEW_CHARS = 1500
REPLY_TEXT_CHARS = 2000
DELTA_MIN_CHARS = 200
DELTA_MIN_SECONDS = 0.1
_EDIT_APPROVAL_KEYS = ("path", "hunks", "explanation", "review", "reason")
_COMMAND_APPROVAL_KEYS = ("argv", "tier", "timeout_s", "reason")


@dataclass
class RunDeps:
    store: RunStore
    workspace: Workspace
    edits: EditService
    checkpoints: Checkpointer
    commands: CommandRunner
    verifier: Verifier | None
    skills: SkillLibrary
    models: ModelProvider
    search: CodeSearch
    broker: Broker
    subagents: SubagentRunner
    budget: Budget
    approval_timeout_s: float = 1800.0
    review_edits: bool = True
    clock: Callable[[], float] = time.monotonic


class _Stop(Exception):
    """Unwinds the step loop with a stop reason. Caught only in AgentRun._run."""

    def __init__(self, reason: StopReason, message: str | None = None):
        super().__init__(reason.value)
        self.reason = reason
        self.message = message


class _DeltaThrottle:
    """Batches streamed model text into model_delta events: at least 200 chars or 100 ms apart."""

    def __init__(self, emit: Emit, clock: Callable[[], float]):
        self._emit = emit
        self._clock = clock
        self._parts: list[str] = []
        self._chars = 0
        self._last = clock()

    async def feed(self, piece: str) -> None:
        self._parts.append(piece)
        self._chars += len(piece)
        if self._chars >= DELTA_MIN_CHARS or self._clock() - self._last >= DELTA_MIN_SECONDS:
            await self.flush()

    async def flush(self) -> None:
        if not self._parts:
            return
        text = "".join(self._parts)
        self._parts = []
        self._chars = 0
        self._last = self._clock()
        await self._emit(make_event("model_delta", text=text))


def _approval_event(action_id: str, kind: ActionKind, payload: dict[str, Any]) -> dict[str, Any]:
    keys = _EDIT_APPROVAL_KEYS if kind is ActionKind.EDIT else _COMMAND_APPROVAL_KEYS
    fields = {key: payload.get(key) for key in keys}
    return make_event("approval_required", action_id=action_id, kind=kind.value,
                      summary=str(payload.get("summary", "")), call_id=payload.get("call_id"), **fields)


def _rejected(kind: str, note: str) -> str:
    text = f"The user rejected this {kind}."
    return f"{text} Note: {note}" if note else text


def _now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


class AgentRun:
    """One run of the agent. `tokens_used` seeds the cumulative token count (input plus output) of a resumed run."""

    def __init__(self, run_id: str, task: str, mode: Mode, deps: RunDeps, *,
                 transcript: list[dict[str, str]] | None = None, steps_done: int = 0,
                 tokens_used: int = 0):
        self.run_id = run_id
        self.task = task
        self.deps = deps
        self.cancel_event = asyncio.Event()
        self._mode = mode
        self._status = RunStatus.QUEUED
        self._transcript = list(transcript) if transcript else None
        self._messages: list[dict[str, str]] | None = None
        self._steps_done = steps_done
        self._tokens_in = tokens_used
        self._tokens_out = 0
        self._waited = 0.0
        self._interrupted = False
        self._pending_mode: tuple[Mode, str] | None = None
        self._pending_expired: list[str] = []
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []
        self._checkpoint_ready = False

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def status(self) -> RunStatus:
        return self._status

    def request_mode(self, mode: Mode, *, by: str = "user") -> None:
        assert_loop_thread()
        self._pending_mode = (mode, by)
        if mode is Mode.PLAN:
            # Switching to plan rejects pending actions now, not at the next step boundary.
            self._pending_expired = self.deps.broker.expire_run(self.run_id, by="mode_switch")

    def cancel(self) -> None:
        assert_loop_thread()
        self.cancel_event.set()

    def interrupt(self) -> None:
        assert_loop_thread()
        self._interrupted = True
        self.cancel_event.set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        assert_loop_thread()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        assert_loop_thread()
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    async def execute(self) -> StopReason:
        assert_loop_thread()
        reason = StopReason.INTERNAL_ERROR
        message: str | None = None
        try:
            reason, message = await self._run()
        except asyncio.CancelledError:
            reason = StopReason.INTERRUPTED if self._interrupted else StopReason.CANCELLED
            raise
        except Exception as exc:
            log.exception("agent run %s failed", self.run_id)
            reason = StopReason.INTERNAL_ERROR
            message = type(exc).__name__
            try:
                await self._emit(make_event("error", code="INTERNAL", message=type(exc).__name__))
            except Exception:
                log.exception("could not report the internal error of run %s", self.run_id)
        finally:
            await self._finish(reason, message)
        return reason

    # ---- events and bookkeeping ----

    async def _emit(self, event: dict[str, Any]) -> dict[str, Any]:
        agent_id = event.get("agent_id", "main")
        if event["type"] in EPHEMERAL_EVENTS:
            enriched = {**event, "run_id": self.run_id, "agent_id": agent_id, "seq": None, "ts": _now_iso()}
        else:
            enriched = self.deps.store.append_event(self.run_id, event, agent_id=agent_id)
        for queue in list(self._subscribers):
            queue.put_nowait(enriched)
        return enriched

    def _audit(self, action: str, outcome: str, *, role: Role | None = None, target: str | None = None,
               detail: dict[str, Any] | None = None, agent_id: str = "main") -> None:
        model = self.deps.models.describe().get(role.value) if role is not None else None
        self.deps.store.audit(run_id=self.run_id, mode=self._mode.value, action=action, outcome=outcome,
                              agent_id=agent_id, role=role.value if role is not None else None,
                              model=model, target=target, detail=detail)

    def _persist(self) -> None:
        self.deps.store.update_run(
            self.run_id,
            steps=self._steps_done,
            tokens_in=self._tokens_in,
            tokens_out=self._tokens_out,
            mode=self._mode.value,
            transcript=list(self._messages or []),
        )

    def _set_status(self, status: RunStatus) -> None:
        self._status = status
        self.deps.store.update_run(self.run_id, status=status.value)

    async def _finish(self, reason: StopReason, message: str | None) -> None:
        status = STOP_STATUS[reason]
        self._status = status
        store = self.deps.store
        if self._messages is not None:
            try:
                self._persist()
            except Exception:
                log.exception("could not save the transcript of run %s", self.run_id)
        try:
            stopped = make_event("stopped", reason=reason.value, status=status.value,
                                 steps=self._steps_done, total_tokens=self._tokens_in + self._tokens_out)
            if message:
                stopped["message"] = message
            await self._emit(stopped)
            store.update_run(self.run_id, status=status.value, stop_reason=reason.value)
            self._audit("run_stop", reason.value, detail={"steps": self._steps_done})
        except Exception:
            log.exception("could not record the stop of run %s", self.run_id)
        try:
            await self.deps.models.restore()
        except Exception:
            log.exception("could not restore the model after run %s", self.run_id)
        if self.deps.verifier is not None:
            try:
                self.deps.verifier.discard(self.run_id)
            except Exception:
                log.exception("could not discard the shadow copy of run %s", self.run_id)

    # ---- the run ----

    async def _run(self) -> tuple[StopReason, str | None]:
        deps = self.deps
        self._set_status(RunStatus.RUNNING)
        start = deps.clock()
        try:
            await self._init_trust()
            if self._transcript:
                self._messages = list(self._transcript)
                await self._emit(make_event("notice", code="RESUMED", message="this run was interrupted and has resumed"))
                self._audit("run_resume", "ok")
            else:
                self._messages = [
                    {"role": "system", "content": system_prompt(deps.skills.index_text())},
                    {"role": "user", "content": self.task},
                    mode_message(self._mode),
                ]
                await self._emit(make_event("run_started", mode=self._mode.value, task=self.task,
                                            roles=deps.models.describe(), budget=asdict(deps.budget)))
                self._audit("run_start", "ok")
            await self._recover(start)
            return await self._loop(start)
        except _Stop as stop:
            return stop.reason, stop.message

    async def _recover(self, start: float) -> None:
        """Finish the work an interrupted run left behind: a pending action, or a tool call with no result."""
        pending = self.deps.store.pending_actions(self.run_id)
        if pending:
            action = pending[0]
            await self._emit(_approval_event(action.id, action.kind, action.payload))
            decision = await self._wait_approval(action)
            await self._finish_pending(action, decision)
            return
        assert self._messages is not None
        last = self._messages[-1]
        if last["role"] == "assistant":
            try:
                name = parse_action(last["content"], arg_models(TOOLSET))
                tool = name.tool if isinstance(name, ToolCall) else "tool"
            except ProtocolError:
                tool = "tool"
            output = "ERROR: interrupted before this tool finished; call it again if still needed"
            self._messages.append(tool_result_message(tool, output))
            await self._emit(make_event("notice", code="INTERRUPTED_TOOL", message=f"{tool} was interrupted"))
            self._persist()

    async def _finish_pending(self, action: PendingAction, decision: Decision) -> None:
        payload = action.payload
        call_id = payload.get("call_id") or f"main-{self._steps_done}"
        if action.kind is ActionKind.EDIT:
            tool = "propose_edit"
            if decision.choice is DecisionChoice.REJECT:
                ok, output = False, _rejected("edit", decision.note)
            else:
                ok, output = await self._resume_edit(action, decision, call_id)
        else:
            tool = "run_command"
            if decision.choice is DecisionChoice.REJECT:
                ok, output = False, _rejected("command", decision.note)
            else:
                ok, output = await self._run_approved_command(
                    list(payload["argv"]), payload.get("timeout_s"), CommandTier(payload["tier"]),
                    call_id, action.id, dict(payload.get("untrusted") or {}))
        await self._emit(make_event("tool_result", call_id=call_id, tool=tool, ok=ok,
                                    preview=output[:PREVIEW_CHARS], chars=len(output)))
        assert self._messages is not None
        self._messages.append(tool_result_message(tool, output))
        self._persist()

    async def _resume_edit(self, action: PendingAction, decision: Decision, call_id: str) -> tuple[bool, str]:
        payload = action.payload
        proposal = EditProposal(
            path=payload["path"],
            blocks=tuple(EditBlock(search=b["search"], replace=b["replace"]) for b in payload["blocks"]),
            explanation=payload.get("explanation", ""),
        )
        try:
            prepared = self.deps.edits.prepare(proposal)
        except EditRejected as exc:
            return False, f"ERROR: {exc.message}"
        if prepared.sha_before != payload.get("sha_before"):
            return False, "ERROR: the file changed while the run was interrupted; read it again"
        return await self._apply_edit(prepared, decision.hunks, call_id, action.id)

    async def _loop(self, start: float) -> tuple[StopReason, str | None]:
        deps = self.deps
        budget = deps.budget
        last_invalid = False
        while True:
            await self._apply_pending_mode()
            due = self._stop_due(start)
            if due is not None:
                return due, None
            step_no = self._steps_done + 1
            await self._emit(make_event("step", step=step_no, max_steps=budget.max_steps))

            role = Role.PLANNER if self._mode is Mode.PLAN else Role.EDITOR
            ctx = ContextBudget(budget.context_tokens, deps.models.count_tokens)
            try:
                fitted, elided = ctx.fit(self._messages or [])
            except ContextExhausted:
                return StopReason.CONTEXT_BUDGET, "the conversation no longer fits the context budget"
            self._messages = fitted
            if elided:
                await self._emit(make_event("notice", code="CONTEXT_ELIDED",
                                            message=f"{elided} older tool result(s) were shortened to fit the context"))
            sent = list(fitted)
            sent_tokens = ctx.used(sent)

            throttle = _DeltaThrottle(self._emit, deps.clock)
            try:
                async with deps.models.use(role, self._emit) as backend:
                    reply = await collect(backend, sent, max_tokens=budget.max_tokens_per_reply,
                                          temperature=budget.temperature, on_delta=throttle.feed)
                await throttle.flush()
            except (BackendError, AgentError) as exc:
                await self._emit(make_event("error", code=exc.code, message=exc.message))
                return StopReason.BACKEND_ERROR, exc.message

            tokens_in = count_messages(sent, deps.models.count_tokens)
            tokens_out = deps.models.count_tokens(reply)
            self._tokens_in += tokens_in
            self._tokens_out += tokens_out
            self._steps_done = step_no
            self._messages.append({"role": "assistant", "content": reply})
            await self._emit(make_event("model_reply", chars=len(reply), tokens=tokens_out,
                                        text=reply[:REPLY_TEXT_CHARS]))
            await self._emit(make_event(
                "context", used_tokens=sent_tokens, budget_tokens=budget.context_tokens,
                total_tokens=self._tokens_in + self._tokens_out, max_total_tokens=budget.max_total_tokens,
                elided=elided))
            self._persist()

            try:
                action = parse_action(reply, arg_models(allowed_tools(self._mode, role)))
            except ProtocolError as exc:
                if last_invalid:
                    await self._emit(make_event("error", code="PROTOCOL_FAILED", message=str(exc)))
                    return StopReason.PROTOCOL_FAILED, str(exc)
                last_invalid = True
                await self._emit(make_event("repair", message=str(exc), attempt=1))
                self._messages.append(repair_message(str(exc)))
                self._persist()
                continue
            last_invalid = False

            if isinstance(action, Final):
                deps.store.update_run(self.run_id, final_text=action.text)
                await self._emit(make_event("final", text=action.text))
                self._persist()
                return StopReason.COMPLETED, None

            assert isinstance(action, ToolCall)
            call_id = f"main-{step_no}"
            await self._emit(make_event("tool_call", call_id=call_id, tool=action.tool, args=action.args))
            self._audit("tool_call", "ok", role=role, target=action.tool,
                        detail={"call_id": call_id, "args": action.args})
            ok, output = await self._dispatch(action, role, call_id)
            await self._emit(make_event("tool_result", call_id=call_id, tool=action.tool, ok=ok,
                                        preview=output[:PREVIEW_CHARS], chars=len(output)))
            self._messages.append(tool_result_message(action.tool, output))
            self._persist()

    def _stop_due(self, start: float) -> StopReason | None:
        budget = self.deps.budget
        now = self.deps.clock()
        for reason in STOP_CHECK_ORDER:
            if reason is StopReason.CANCELLED and self.cancel_event.is_set():
                return StopReason.INTERRUPTED if self._interrupted else StopReason.CANCELLED
            if reason is StopReason.TIME_BUDGET and now - start - self._waited > budget.max_seconds:
                return StopReason.TIME_BUDGET
            if reason is StopReason.TOKEN_BUDGET and self._tokens_in + self._tokens_out >= budget.max_total_tokens:
                return StopReason.TOKEN_BUDGET
            if reason is StopReason.MAX_STEPS and self._steps_done >= budget.max_steps:
                return StopReason.MAX_STEPS
        return None

    async def _apply_pending_mode(self) -> None:
        if self._pending_mode is None:
            return
        mode, by = self._pending_mode
        expired = self._pending_expired
        self._pending_mode = None
        self._pending_expired = []
        if mode is self._mode:
            return
        self._mode = mode
        assert self._messages is not None
        self._messages.append(mode_message(mode, changed_by=by if by == "user" else None))
        await self._emit(make_event("mode_changed", mode=mode.value, by=by, expired_actions=expired))
        self._audit("mode_change", mode.value, detail={"by": by, "expired": expired})
        self._persist()

    # ---- dispatch ----

    async def _dispatch(self, action: ToolCall, role: Role, call_id: str) -> tuple[bool, str]:
        kind = TOOLSET[action.tool].kind
        if kind in (ToolKind.READ, ToolKind.SEARCH):
            return await self._read(action)
        if kind is ToolKind.SKILL:
            return await self._skill(action)
        if kind is ToolKind.SUBAGENT:
            return await self._subagents(action)
        if kind is ToolKind.EDIT:
            return await self._propose_edit(action, role, call_id)
        return await self._run_command(action, call_id)

    async def _read(self, action: ToolCall) -> tuple[bool, str]:
        try:
            output = await asyncio.to_thread(execute_read_tool, action.tool, action.args,
                                             self.deps.workspace, self.deps.search)
        except (ToolError, SandboxError) as exc:
            return False, f"ERROR: {exc}"
        return True, output

    async def _skill(self, action: ToolCall) -> tuple[bool, str]:
        if action.tool == "list_skills":
            return True, self.deps.skills.index_text()
        name = action.args["name"]
        try:
            skill = self.deps.skills.load(name)
        except AgentError as exc:
            return False, f"ERROR: {exc.message}"
        await self._emit(make_event("skill_loaded", name=name, origin=skill.meta.origin))
        self._audit("load_skill", "ok", target=name, detail={"origin": skill.meta.origin})
        return True, f"# Skill: {name}\n{skill.body}"

    async def _subagents(self, action: ToolCall) -> tuple[bool, str]:
        goals = list(action.args["goals"])
        findings = await self.deps.subagents.run_explorers(self.run_id, goals, emit=self._emit,
                                                           cancel=self.cancel_event)
        lines: list[str] = []
        for finding in findings:
            status = "ok" if finding.ok else "failed"
            lines.append(f"[{finding.agent_id}] {status}: {finding.summary or finding.error or ''}")
            for ref in finding.files:
                suffix = f":{ref.lines}" if ref.lines else ""
                why = f" - {ref.why}" if ref.why else ""
                lines.append(f"  file: {ref.path}{suffix}{why}")
            self._audit("subagent", status, agent_id=finding.agent_id, target=finding.goal,
                        detail={"steps": finding.steps})
        return True, "\n".join(lines) or "(no findings)"

    # ---- trust ledger (see trust.py and the rule in commands.py) ----

    def _root_key(self) -> str:
        return project_key(self.deps.workspace.root)

    def _prune_top(self) -> set[str]:
        root = self.deps.workspace.root
        venvs = {n for n in (".venv", "venv") if (root / n / "pyvenv.cfg").is_file()}
        return venvs | {"data"}

    def _skip_real(self) -> list[str]:
        return [str(Path(p).resolve()) for p in self.deps.workspace.extra_refused]

    async def _init_trust(self) -> None:
        """Mark the project root as baselined once, with an empty baseline: no code file on disk is trusted
        until the user approves a step that runs or writes it. Files from before this ledger existed may have
        been written by unreviewed runs, and git HEAD is not a reliable signal for them, so nothing is inferred."""
        key = self._root_key()
        if self.deps.store.trust_baselined(key):
            return
        self.deps.store.trust_baseline(key, {})
        self._audit("trust_baseline", "ok", detail={"files": 0})

    async def _untrusted_code(self, argv: list[str] | None = None) -> dict[str, str]:
        """Watched files whose content is not trusted. {"*": "too-large"} when the scan gave up."""
        key = self._root_key()
        extra = set(self.deps.store.watched(key)) | set(self._argv_files(argv or []))
        manifest = await asyncio.to_thread(SCANNER.scan, self.deps.workspace.root, prune_top=self._prune_top(),
                                           extra=sorted(extra), skip_real=self._skip_real())
        if manifest is None:
            return {"*": "too-large"}
        return untrusted(manifest, self.deps.store.trusted(key))

    def _argv_files(self, argv: list[str]) -> list[str]:
        """Command arguments that name existing project files (pytest positional files, doctest .txt/.rst; E7)."""
        ws = self.deps.workspace
        out: list[str] = []
        for arg in argv[1:]:
            if arg.startswith("-"):
                continue
            try:
                path = ws.resolve(arg.split("::", 1)[0])
                if path.is_file():
                    out.append(ws.rel(path))
            except (SandboxError, OSError, ValueError):
                continue  # classify already refused what the sandbox would refuse
        return out

    async def _guard_code(self, bad: dict[str, str], *, via: str, target: str) -> str:
        names = sorted(bad)
        if "*" in bad:
            message = "the project is too large to check for unreviewed code, so running it needs approval"
        else:
            setup = [n for n in names if is_test_setup_path(n)]
            code = [n for n in names if not is_test_setup_path(n)]
            parts = []
            for label, group in (("test setup files", setup), ("code files", code)):
                if group:
                    shown = ", ".join(group[:5]) + (f" (+{len(group) - 5} more)" if len(group) > 5 else "")
                    parts.append(f"{label} {shown}")
            message = (f"this run changed {' and '.join(parts)}, which have not been reviewed; "
                       "running project code needs approval")
        await self._emit(make_event("notice", code="CODE_NOT_REVIEWED", message=message))
        self._audit("code_guard", "ask", role=Role.EDITOR, target=target,
                    detail={"via": via, "files": names[:20], "count": len(names)})
        return message

    async def _propose_edit(self, action: ToolCall, role: Role, call_id: str) -> tuple[bool, str]:
        args = action.args
        explanation = args.get("explanation", "")
        blocks = [{"search": b["search"], "replace": b["replace"]} for b in args["blocks"]]
        proposal = EditProposal(
            path=args["path"],
            blocks=tuple(EditBlock(search=b["search"], replace=b["replace"]) for b in blocks),
            explanation=explanation,
        )
        try:
            prepared = self.deps.edits.prepare(proposal)
        except EditRejected as exc:
            await self._emit(make_event("edit_rejected", path=proposal.path, code=exc.code,
                                        reason=exc.message, call_id=call_id))
            self._audit("edit_rejected", exc.code, role=role, target=proposal.path,
                        detail={"reason": exc.message})
            return False, f"ERROR: {exc.message}"

        review: dict[str, str] | None = None
        if self.deps.review_edits:
            verdict, notes = await self._review(prepared, explanation, role)
            review = {"verdict": verdict, "notes": notes}

        reason: str | None = None
        if self._mode is Mode.AUTO:
            verifier = self.deps.verifier
            setup_edit = is_test_setup_path(prepared.path) or shadows_module(prepared.path)
            # Any untrusted code-bearing file (not only test setup) can run during the shadow verify: ask first.
            untrusted_code = await self._untrusted_code()
            if setup_edit or untrusted_code:
                reason = await self._guard_code({prepared.path: "proposed"} | untrusted_code, via="verify",
                                                target=prepared.path)
            elif verifier is None or not verifier.available():
                await self._emit(make_event("notice", code="VERIFY_UNAVAILABLE",
                                            message="no test command is configured, so this edit needs approval"))
                reason = "no test command configured"
            else:
                result = await self._verify(verifier, prepared, call_id, role)
                if isinstance(result, str):
                    return False, result
                if review is not None and review["verdict"] == "concerns":
                    await self._emit(make_event("notice", code="REVIEW_CONCERNS", message=review["notes"]))
                    reason = f"the reviewer raised concerns: {review['notes']}"
                else:
                    return await self._apply_edit(prepared, None, call_id, None)

        payload = {
            "summary": f"edit {prepared.path}" + (f": {explanation}" if explanation else ""),
            "call_id": call_id,
            "path": prepared.path,
            "blocks": blocks,
            "explanation": explanation,
            "sha_before": prepared.sha_before,
            "hunks": [{"index": i, "diff": diff} for i, diff in enumerate(prepared.hunks)],
            "review": review,
            "reason": reason,
        }
        pending, decision = await self._request_approval(ActionKind.EDIT, payload)
        if decision.choice is DecisionChoice.REJECT:
            return False, _rejected("edit", decision.note)
        return await self._apply_edit(prepared, decision.hunks, call_id, pending.id)

    async def _review(self, prepared: PreparedEdit, explanation: str, role: Role) -> tuple[str, str]:
        messages = [
            {"role": "system", "content": reviewer_system_prompt()},
            reviewer_user_message(self.task, prepared.path, prepared.diff, explanation),
        ]
        try:
            async with self.deps.models.use(Role.REVIEWER, self._emit) as backend:
                reply = await collect(backend, messages, max_tokens=self.deps.budget.max_tokens_per_reply,
                                      temperature=self.deps.budget.temperature)
        except (BackendError, AgentError):
            return "concerns", "review unavailable"
        verdict, notes = parse_review(reply)
        self._audit("review", verdict, role=Role.REVIEWER, target=prepared.path, detail={"notes": notes})
        return verdict, notes

    async def _verify(self, verifier: Verifier, prepared: PreparedEdit, call_id: str,
                      role: Role) -> str | None:
        """Run the shadow tests. Returns None on success, or the error text for the model."""
        argv = list(getattr(verifier, "verify_argv", ()))
        await self._emit(make_event("verify_started", path=prepared.path, argv=argv, call_id=call_id))
        try:
            result = await verifier.verify(self.run_id, prepared.path, self.deps.edits.render(prepared),
                                           cancel=self.cancel_event)
        except AgentError as exc:
            return f"ERROR: {exc.message}"
        ok = result.exit_code == 0 and not result.timed_out
        tail = result.output[-COMMAND_PREVIEW_CHARS:]
        await self._emit(make_event("verify_result", path=prepared.path, ok=ok, exit_code=result.exit_code,
                                    preview=tail, timed_out=result.timed_out, duration_ms=result.duration_ms,
                                    call_id=call_id))
        self._audit("verify", "ok" if ok else "failed", role=role, target=prepared.path,
                    detail={"exit_code": result.exit_code})
        if not ok:
            return f"ERROR: tests failed after this edit; it was not applied.\n{tail}"
        return None

    async def _apply_edit(self, prepared: PreparedEdit, hunks: tuple[int, ...] | None, call_id: str,
                          action_id: str | None) -> tuple[bool, str]:
        deps = self.deps
        if not self._checkpoint_ready:
            directory = deps.checkpoints.open(self.run_id)
            deps.store.set_checkpoint(self.run_id, checkpoint_dir=directory)
            self._checkpoint_ready = True
        try:
            deps.checkpoints.before_write(self.run_id, prepared.path)
            applied = deps.edits.apply(prepared, hunks)
        except EditRejected as exc:
            return False, f"ERROR: {exc.message}"
        deps.checkpoints.after_write(self.run_id, prepared.path, applied.sha_after)
        key = self._root_key()
        if action_id is None:  # applied without approval (auto mode after verify): watched until trusted
            deps.store.watch(key, [prepared.path], reason="auto_edit", run_id=self.run_id)
        else:  # the user approved this content (all or some hunks)
            deps.store.trust(key, {prepared.path: applied.sha_after}, source="approved_edit", run_id=self.run_id)
        total = len(prepared.hunks)
        rejected = [i for i in range(total) if i not in applied.applied_hunks]
        output = f"Applied hunks {list(applied.applied_hunks)} of {total} to {prepared.path}"
        if rejected:
            output += f"; hunks {rejected} were rejected by the user"
        fields: dict[str, Any] = {"path": prepared.path, "applied_hunks": list(applied.applied_hunks),
                                  "sha_after": applied.sha_after, "diff": applied.diff, "call_id": call_id}
        if action_id is not None:
            fields["action_id"] = action_id
        await self._emit(make_event("edit_applied", **fields))
        self._audit("edit_applied", "ok", role=Role.EDITOR, target=prepared.path,
                    detail={"hunks": list(applied.applied_hunks), "sha_after": applied.sha_after})
        return True, output

    async def _run_command(self, action: ToolCall, call_id: str) -> tuple[bool, str]:
        argv = list(action.args["argv"])
        timeout_s = action.args.get("timeout_s")
        refusal = ""
        try:
            tier = self.deps.commands.classify(argv)
            if tier is CommandTier.REFUSE:
                refusal = self.deps.commands.explain_refusal(argv)
        except AgentError as exc:
            tier, refusal = CommandTier.REFUSE, exc.message
        if tier is CommandTier.REFUSE:
            self._audit("command_refused", "refused", role=Role.EDITOR, target=" ".join(argv),
                        detail={"reason": refusal})
            return False, f"ERROR: {refusal}"

        reason: str | None = None
        bad: dict[str, str] = await self._untrusted_code(argv) if runs_project_code(argv) else {}
        if self._mode is Mode.AUTO and tier is CommandTier.ASK:
            reason = "this command needs approval"
        elif self._mode is Mode.AUTO and carries_code(argv):
            reason = "this command runs code given in its arguments"
        if bad and reason is None:
            reason = await self._guard_code(bad, via="command", target=" ".join(argv))
        if self._mode is Mode.MANUAL or reason is not None:
            payload = {"summary": "run " + " ".join(argv), "call_id": call_id, "argv": argv,
                       "tier": tier.value, "timeout_s": timeout_s, "reason": reason, "untrusted": bad}
            pending, decision = await self._request_approval(ActionKind.COMMAND, payload)
            if decision.choice is DecisionChoice.REJECT:
                return False, _rejected("command", decision.note)
            return await self._run_approved_command(argv, timeout_s, tier, call_id, pending.id, bad)
        return await self._execute_command(argv, timeout_s, tier, call_id, None)

    async def _run_approved_command(self, argv: list[str], timeout_s: int | float | None, tier: CommandTier,
                                    call_id: str, action_id: str | None,
                                    approved: dict[str, str]) -> tuple[bool, str]:
        """Run a command the user approved. Project code is re-checked first: files may have changed while the
        approval was pending (the user approved the list shown). Those are trusted now; anything the command
        writes is watched."""
        if runs_project_code(argv):
            now = await self._untrusted_code(argv)  # re-check: files may have changed while waiting
            changed_msg = ("ERROR: project files changed while the approval was pending; "
                           "run the command again to review the new changes")
            if "*" in now or "*" in approved:
                if "*" not in approved:
                    return False, changed_msg
                # Too large to check and the user approved running unchecked code: trust nothing.
            elif any(approved.get(p) != d for p, d in now.items()):
                return False, changed_msg
            elif now:
                self.deps.store.trust(self._root_key(), now, source="approved_command", run_id=self.run_id)
            if approved:  # this command runs code the user had not reviewed: everything it writes is watched
                before = await asyncio.to_thread(stat_snapshot, self.deps.workspace.root, self._prune_top())
                try:
                    return await self._execute_command(argv, timeout_s, tier, call_id, action_id)
                finally:
                    after = await asyncio.to_thread(stat_snapshot, self.deps.workspace.root, self._prune_top())
                    written = written_paths(before, after)
                    if written:
                        self.deps.store.watch(self._root_key(), written, reason="command_write",
                                              run_id=self.run_id)
                        self._audit("command_writes", "watched", target=" ".join(argv),
                                    detail={"count": len(written), "files": written[:20]})
        return await self._execute_command(argv, timeout_s, tier, call_id, action_id)

    async def _execute_command(self, argv: list[str], timeout_s: int | float | None, tier: CommandTier,
                               call_id: str, action_id: str | None) -> tuple[bool, str]:
        fields: dict[str, Any] = {"argv": argv, "tier": tier.value, "call_id": call_id}
        if action_id is not None:
            fields["action_id"] = action_id
        await self._emit(make_event("command_started", **fields))
        try:
            result = await self.deps.commands.run(argv, timeout_s=timeout_s, cancel=self.cancel_event)
        except AgentError as exc:
            self._audit("command_run", "error", role=Role.EDITOR, target=" ".join(argv),
                        detail={"code": exc.code})
            return False, f"ERROR: {exc.message}"
        result_fields: dict[str, Any] = {
            "argv": argv, "exit_code": result.exit_code, "timed_out": result.timed_out,
            "preview": result.output[-COMMAND_PREVIEW_CHARS:], "truncated": result.truncated,
            "duration_ms": result.duration_ms, "call_id": call_id,
        }
        if action_id is not None:
            result_fields["action_id"] = action_id
        await self._emit(make_event("command_result", **result_fields))
        self._audit("command_run", "ok" if result.exit_code == 0 else "failed", role=Role.EDITOR,
                    target=" ".join(argv), detail={"exit_code": result.exit_code})
        head = "timed out" if result.timed_out else f"exit code {result.exit_code}"
        return result.exit_code == 0 and not result.timed_out, f"{head}\n{result.output}"

    # ---- approvals ----

    async def _request_approval(self, kind: ActionKind, payload: dict[str, Any]) -> tuple[PendingAction, Decision]:
        pending = self.deps.broker.open(self.run_id, kind, payload)
        await self._emit(_approval_event(pending.id, kind, payload))
        decision = await self._wait_approval(pending)
        return pending, decision

    async def _wait_approval(self, action: PendingAction) -> Decision:
        deps = self.deps
        self._set_status(RunStatus.WAITING)
        started = deps.clock()
        try:
            decision = await deps.broker.wait(action.id, timeout_s=deps.approval_timeout_s,
                                              cancel=self.cancel_event)
        except ApprovalTimeout:
            self._waited += deps.clock() - started
            await self._emit(make_event("approval_resolved", action_id=action.id,
                                        choice=DecisionChoice.REJECT.value, by="timeout"))
            raise _Stop(StopReason.APPROVAL_TIMEOUT, "an approval was not answered in time")
        except ApprovalCancelled:
            self._waited += deps.clock() - started
            if self._interrupted:
                raise _Stop(StopReason.INTERRUPTED, "interrupted while waiting for an approval; it stays pending")
            deps.broker.expire_run(self.run_id, by="cancel")
            await self._emit(make_event("approval_resolved", action_id=action.id,
                                        choice=DecisionChoice.REJECT.value, by="cancel"))
            raise _Stop(StopReason.CANCELLED, "cancelled while waiting for an approval")
        self._waited += deps.clock() - started
        self._set_status(RunStatus.RUNNING)
        fields: dict[str, Any] = {"action_id": action.id, "choice": decision.choice.value, "by": decision.by}
        if decision.hunks is not None:
            fields["hunks"] = list(decision.hunks)
        if decision.note:
            fields["note"] = decision.note
        await self._emit(make_event("approval_resolved", **fields))
        self._audit("approval_decision", decision.choice.value, target=action.payload.get("path"),
                    detail={"action_id": action.id, "by": decision.by})
        return decision
