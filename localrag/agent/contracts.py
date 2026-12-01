from __future__ import annotations

import enum
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from localrag.agent.backend import Backend  # pre-existing Protocol


class Mode(str, enum.Enum):
    PLAN = "plan"
    MANUAL = "manual"
    AUTO = "auto"


class Role(str, enum.Enum):
    PLANNER = "planner"
    EXPLORER = "explorer"
    EDITOR = "editor"
    REVIEWER = "reviewer"


class RunStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting"
    DONE = "done"
    STOPPED = "stopped"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    DISCARDED = "discarded"


TERMINAL_STATUSES: frozenset[RunStatus] = frozenset(
    {RunStatus.DONE, RunStatus.STOPPED, RunStatus.FAILED, RunStatus.DISCARDED}
)
LIVE_STATUSES: frozenset[RunStatus] = frozenset(
    {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.WAITING}
)


class StopReason(str, enum.Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    MAX_STEPS = "max_steps"
    TIME_BUDGET = "time_budget"
    TOKEN_BUDGET = "token_budget"
    CONTEXT_BUDGET = "context_budget"
    PROTOCOL_FAILED = "protocol_failed"
    BACKEND_ERROR = "backend_error"
    APPROVAL_TIMEOUT = "approval_timeout"
    INTERRUPTED = "interrupted"
    DISCARDED = "discarded"
    INTERNAL_ERROR = "internal_error"


# COMPLETED->DONE; CANCELLED, MAX_STEPS, TIME_BUDGET, TOKEN_BUDGET, CONTEXT_BUDGET, APPROVAL_TIMEOUT->STOPPED;
# PROTOCOL_FAILED, BACKEND_ERROR, INTERNAL_ERROR->FAILED; INTERRUPTED->INTERRUPTED; DISCARDED->DISCARDED
STOP_STATUS: dict[StopReason, RunStatus] = {
    StopReason.COMPLETED: RunStatus.DONE,
    StopReason.CANCELLED: RunStatus.STOPPED,
    StopReason.MAX_STEPS: RunStatus.STOPPED,
    StopReason.TIME_BUDGET: RunStatus.STOPPED,
    StopReason.TOKEN_BUDGET: RunStatus.STOPPED,
    StopReason.CONTEXT_BUDGET: RunStatus.STOPPED,
    StopReason.APPROVAL_TIMEOUT: RunStatus.STOPPED,
    StopReason.PROTOCOL_FAILED: RunStatus.FAILED,
    StopReason.BACKEND_ERROR: RunStatus.FAILED,
    StopReason.INTERNAL_ERROR: RunStatus.FAILED,
    StopReason.INTERRUPTED: RunStatus.INTERRUPTED,
    StopReason.DISCARDED: RunStatus.DISCARDED,
}

# When several fire at the same step boundary the first in this order wins (deterministic).
STOP_CHECK_ORDER: tuple[StopReason, ...] = (
    StopReason.CANCELLED,
    StopReason.TIME_BUDGET,
    StopReason.TOKEN_BUDGET,
    StopReason.CONTEXT_BUDGET,
    StopReason.MAX_STEPS,
)


class ActionKind(str, enum.Enum):
    EDIT = "edit"
    COMMAND = "command"


class DecisionChoice(str, enum.Enum):
    APPROVE = "approve"
    REJECT = "reject"


class CommandTier(str, enum.Enum):
    ALLOW = "allow"
    ASK = "ask"
    REFUSE = "refuse"


class AgentError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class EditBlock:
    search: str
    replace: str


@dataclass(frozen=True)
class EditProposal:
    path: str  # workspace-relative
    blocks: tuple[EditBlock, ...]
    explanation: str = ""


@dataclass(frozen=True)
class PreparedEdit:
    path: str  # workspace-relative, posix
    existed: bool
    sha_before: str | None  # sha256 hex of original bytes; None for a new file
    original: str  # decoded original text ("" for a new file)
    newline: str  # "\n" or "\r\n" (detected from the original; "\n" for new files)
    blocks: tuple[EditBlock, ...]  # newline-normalised to the file's style
    spans: tuple[tuple[int, int], ...]  # [start, end) char offsets of each block's search text in original
    hunks: tuple[str, ...]  # unified diff text per block (index = hunk index)
    diff: str  # unified diff of all blocks applied


@dataclass(frozen=True)
class AppliedEdit:
    path: str
    sha_before: str | None
    sha_after: str
    applied_hunks: tuple[int, ...]
    diff: str  # unified diff of the hunks actually applied


@dataclass(frozen=True)
class CommandPolicy:
    allow: tuple[tuple[str, ...], ...]
    ask: tuple[tuple[str, ...], ...]
    ask_flags: tuple[str, ...] = (
        "--fix", "--fix-only", "--add-noqa", "--unsafe-fixes", "--write", "-w", "-i",
        "--junitxml", "--junit-xml", "--debug", "--log-file", "--resultlog", "--result-log", "--report-log",
        "--html", "--cov", "--cov-report", "--snapshot-update", "--update-snapshots", "--cache-clear",
    )
    timeout_s: float = 120.0
    max_timeout_s: float = 600.0
    output_cap_chars: int = 12000
    require_sandbox: bool = True


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    exit_code: int | None  # None when killed (timeout/cancel)
    timed_out: bool
    cancelled: bool
    output: str  # stdout+stderr interleaved, capped (head + "\n...[N chars omitted]...\n" + tail)
    truncated: bool
    duration_ms: int


@dataclass(frozen=True)
class SkillMeta:
    name: str
    description: str
    when_to_use: str
    origin: Literal["project", "user", "builtin"]


@dataclass(frozen=True)
class Skill:
    meta: SkillMeta
    body: str  # the markdown after the frontmatter (the steps)


@dataclass(frozen=True)
class RoleSpec:
    role: Role
    backend: Literal["mlx", "openai"]
    model: str = ""  # mlx: HF id, "" = the loaded model; openai: model name, "" = agent.openai_model
    base_url: str = ""  # openai only; "" = agent.openai_base_url
    fallback: Literal["default", "none"] = "default"


@dataclass(frozen=True)
class Budget:
    max_steps: int = 25
    max_seconds: float = 900.0
    max_total_tokens: int = 120_000
    context_tokens: int = 12_000
    max_tokens_per_reply: int = 900
    temperature: float = 0.1


@dataclass
class PendingAction:
    id: str  # secrets.token_urlsafe(16); the "decision id"
    run_id: str
    kind: ActionKind
    payload: dict[str, Any]
    status: Literal["pending", "approved", "rejected", "expired"] = "pending"
    created_at: str = ""
    decided_by: str | None = None  # user | policy | mode_switch | timeout | cancel | discard
    hunks: tuple[int, ...] | None = None
    note: str = ""


@dataclass(frozen=True)
class Decision:
    action_id: str
    choice: DecisionChoice
    hunks: tuple[int, ...] | None = None  # edits only; None = all hunks
    note: str = ""
    by: str = "user"


@dataclass(frozen=True)
class FileRef:
    path: str
    lines: str = ""  # "12-40" or ""
    why: str = ""


@dataclass(frozen=True)
class Finding:
    agent_id: str  # "explorer-1" ...
    goal: str
    ok: bool
    summary: str  # <= 1200 chars
    files: tuple[FileRef, ...] = ()  # <= 10
    error: str | None = None
    steps: int = 0


@dataclass(frozen=True)
class CheckpointEntry:
    path: str
    existed: bool
    sha_before: str | None
    sha_after: str | None
    snapshot: str | None  # file name inside the checkpoint dir, None when existed is False
    mode: int | None  # st_mode & 0o777 of the original


@dataclass(frozen=True)
class UndoResult:
    restored: tuple[str, ...]
    removed: tuple[str, ...]  # files the run created, deleted on undo
    conflicts: tuple[str, ...]  # files changed after the run (only non-empty with force=True)


Emit = Callable[[dict[str, Any]], Awaitable[None]]

# ---- event schema ----
# Required fields per event type (AP 2.3). "type" is implicit.
EVENT_FIELDS: dict[str, tuple[str, ...]] = {
    "run_started": ("mode", "task", "roles", "budget"),
    "step": ("step", "max_steps"),
    "model_delta": ("text",),
    "model_reply": ("chars", "tokens"),
    "repair": ("message",),
    "tool_call": ("call_id", "tool", "args"),
    "tool_result": ("call_id", "tool", "ok", "preview"),
    "context": ("used_tokens", "budget_tokens", "total_tokens", "max_total_tokens"),
    "approval_required": ("action_id", "kind", "summary"),
    "approval_resolved": ("action_id", "choice", "by"),
    "edit_rejected": ("path", "code", "reason"),
    "verify_started": ("path", "argv"),
    "verify_result": ("path", "ok", "exit_code", "preview"),
    "edit_applied": ("path", "applied_hunks", "sha_after", "diff"),
    "command_started": ("argv", "tier"),
    "command_result": ("argv", "exit_code", "timed_out", "preview", "truncated", "duration_ms"),
    "skill_loaded": ("name", "origin"),
    "subagent_started": ("goal",),
    "subagent_finished": ("ok", "summary"),
    "notice": ("code", "message"),
    "mode_changed": ("mode", "by"),
    "final": ("text",),
    "error": ("code", "message"),
    "stopped": ("reason", "status"),
    "undo": ("restored", "removed", "conflicts"),
}

EPHEMERAL_EVENTS: frozenset[str] = frozenset({"model_delta"})


def make_event(type_: str, **fields: Any) -> dict[str, Any]:
    """Return {"type": type_, **fields}. ValueError on an unknown type or a missing required field.
    Extra fields are allowed (optional fields listed in 2.3)."""
    if type_ not in EVENT_FIELDS:
        raise ValueError(f"unknown event type: {type_!r}")
    missing = [name for name in EVENT_FIELDS[type_] if name not in fields]
    if missing:
        raise ValueError(f"event {type_!r} is missing required field(s): {', '.join(missing)}")
    return {"type": type_, **fields}


# ---- service protocols (implemented by later packages; the runner depends only on these) ----
class RunStore(Protocol):
    def create_run(self, run_id: str, *, task: str, mode: Mode, project_root: str,
                   roles: dict[str, str], budget: dict[str, Any]) -> None: ...
    def get_run(self, run_id: str) -> dict[str, Any] | None: ...
    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def update_run(self, run_id: str, **fields: Any) -> None: ...
    def append_event(self, run_id: str, event: dict[str, Any], *, agent_id: str = "main") -> dict[str, Any]: ...
    def events_after(self, run_id: str, after: int, limit: int = 1000) -> list[dict[str, Any]]: ...
    def add_action(self, action: PendingAction) -> None: ...
    def get_action(self, action_id: str) -> PendingAction | None: ...
    def pending_actions(self, run_id: str) -> list[PendingAction]: ...
    def resolve_action(self, action_id: str, *, status: str, decided_by: str,
                       hunks: tuple[int, ...] | None = None, note: str = "") -> bool: ...
    def set_checkpoint(self, run_id: str, *, checkpoint_dir: str) -> None: ...
    def get_checkpoint(self, run_id: str) -> dict[str, Any] | None: ...
    def set_checkpoint_status(self, run_id: str, status: str) -> None: ...
    def audit(self, *, run_id: str | None, mode: str, action: str, outcome: str, agent_id: str = "main",
              role: str | None = None, model: str | None = None, target: str | None = None,
              detail: dict[str, Any] | None = None) -> None: ...
    def audit_entries(self, run_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]: ...
    def recover_interrupted(self) -> int: ...
    def trust_baselined(self, root: str) -> bool: ...
    def trust_baseline(self, root: str, entries: dict[str, str]) -> None: ...
    def trusted(self, root: str) -> dict[str, str]: ...
    def trust(self, root: str, entries: dict[str, str], *, source: str, run_id: str | None) -> None: ...
    def watch(self, root: str, paths: Iterable[str], *, reason: str, run_id: str | None) -> None: ...
    def watched(self, root: str) -> list[str]: ...


class EditService(Protocol):
    def prepare(self, proposal: EditProposal) -> PreparedEdit: ...
    def render(self, prepared: PreparedEdit, hunks: Sequence[int] | None = None) -> str: ...
    def apply(self, prepared: PreparedEdit, hunks: Sequence[int] | None = None) -> AppliedEdit: ...


class Checkpointer(Protocol):
    def open(self, run_id: str) -> str: ...
    def before_write(self, run_id: str, rel: str) -> None: ...
    def after_write(self, run_id: str, rel: str, sha_after: str) -> None: ...
    def entries(self, run_id: str) -> list[CheckpointEntry]: ...
    def has(self, run_id: str) -> bool: ...
    def undo(self, run_id: str, *, force: bool = False) -> UndoResult: ...


class CommandRunner(Protocol):
    def classify(self, argv: Sequence[str]) -> CommandTier: ...
    def explain_refusal(self, argv: Sequence[str]) -> str: ...
    async def run(self, argv: Sequence[str], *, timeout_s: float | None = None, cwd: Path | None = None,
                  cancel: "asyncio.Event | None" = None) -> CommandResult: ...


class Verifier(Protocol):
    def available(self) -> bool: ...
    async def verify(self, run_id: str, rel: str, new_content: str, *,
                     cancel: "asyncio.Event | None" = None) -> CommandResult: ...
    def discard(self, run_id: str) -> None: ...


class SkillLibrary(Protocol):
    def list(self) -> list[SkillMeta]: ...
    def load(self, name: str) -> Skill: ...
    def index_text(self) -> str: ...


class CodeSearch(Protocol):
    def search_code(self, query: str, top_k: int = 8) -> str: ...
    def find_symbol(self, name: str, kind: str = "any", path: str = ".") -> str: ...


class ModelProvider(Protocol):
    def describe(self) -> dict[str, str]: ...  # role value -> "mlx:<model>" | "openai:<model>"
    def use(self, role: Role, emit: Emit) -> AbstractAsyncContextManager[Backend]: ...
    def count_tokens(self, text: str) -> int: ...
    async def restore(self) -> None: ...


class ApprovalBroker(Protocol):
    async def request(self, run_id: str, kind: ActionKind, payload: dict[str, Any], *,
                      timeout_s: float, cancel: "asyncio.Event") -> Decision: ...
    async def wait_existing(self, action: PendingAction, *, timeout_s: float, cancel: "asyncio.Event") -> Decision: ...
    def decide(self, run_id: str, action_id: str, choice: DecisionChoice, *,
               hunks: Sequence[int] | None = None, note: str = "", by: str = "user") -> PendingAction: ...
    def expire_run(self, run_id: str, *, by: str) -> list[str]: ...


class SubagentRunner(Protocol):
    async def run_explorers(self, run_id: str, goals: Sequence[str], *, emit: Emit,
                            cancel: "asyncio.Event") -> list[Finding]: ...


# AgentError code -> HTTP status for the routes (AP 2.1 normative list).
ERROR_STATUS: dict[str, int] = {
    "RUN_NOT_FOUND": 404,
    "ACTION_NOT_FOUND": 404,
    "NO_CHECKPOINT": 404,
    "SKILL_NOT_FOUND": 404,
    "ACTION_RESOLVED": 409,
    "RUN_FINISHED": 409,
    "UNDO_ROOT_MISMATCH": 409,
    "RUN_LIVE": 409,
    "RUN_NOT_RESUMABLE": 409,
    "AGENT_BUSY": 409,
    "UNDO_CONFLICT": 409,
    "ALREADY_UNDONE": 409,
    "MODEL_BORROWED": 409,
    "BAD_HUNKS": 400,
    "BAD_MODE": 400,
    "WORKSPACE_INVALID": 400,
    "BACKEND_NOT_LOCAL": 400,
    "BACKEND_CONFIG": 400,
    "AGENT_PAUSED_TRAINING": 423,
    "MODEL_NOT_READY": 503,
    "COMMAND_SANDBOX_UNAVAILABLE": 503,
}
