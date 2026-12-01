"""Agent runs (SSE), decisions, undo, skills and settings. Every handler is async: the run manager and broker
are event-loop objects, so they are never called from a threadpool."""
from __future__ import annotations

import dataclasses
import json
import os
import re
from pathlib import Path
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from fastapi import APIRouter, Body, Header, Query, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from localrag.agent.backend import BackendError, OpenAICompatBackend
from localrag.agent.commands import SANDBOX_EXEC
from localrag.agent.contracts import ERROR_STATUS, AgentError, DecisionChoice, Mode, Role
from localrag.agent.skills import FileSkillLibrary
from localrag.agent.wiring import budget, project_workspace, role_specs
from localrag.errors import AppError

router = APIRouter()

_RUN_ID = re.compile(r"^[0-9a-f]{32}$")
_MODES = Literal["plan", "manual", "auto"]


class AgentRunIn(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    mode: _MODES | None = None
    max_steps: int | None = Field(default=None, ge=1, le=100)


class DecisionIn(BaseModel):
    action_id: str = Field(min_length=1, max_length=64)
    choice: Literal["approve", "reject"]
    hunks: list[int] | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)


class ModeIn(BaseModel):
    mode: _MODES


class UndoIn(BaseModel):
    force: bool = False


@contextmanager
def _agent_errors() -> Iterator[None]:
    """Maps the agent's own errors to the HTTP error body used by the rest of the API."""
    try:
        yield
    except AgentError as exc:
        raise AppError(exc.code, ERROR_STATUS.get(exc.code, 400), exc.message, exc.details) from exc


def _manager(request: Request):
    return request.app.state.agent


def _require_run(request: Request, run_id: str) -> dict[str, Any]:
    if not _RUN_ID.match(run_id):
        raise AppError("RUN_NOT_FOUND", 404, "no such run")
    row = request.app.state.agent.store.get_run(run_id)
    if row is None:
        raise AppError("RUN_NOT_FOUND", 404, "no such run")
    return row


async def _check_default_backend(app: Any) -> None:
    """Refuses a start or resume the default role cannot serve. Tests inject a backend factory instead."""
    if app.state.agent_backend_factory is not None:
        return
    cfg = app.state.settings.agent
    if cfg.backend == "mlx":
        engine = app.state.engine
        if engine is None or engine.state.state != "ready":
            state = engine.state.state if engine else "unloaded"
            raise AppError("MODEL_NOT_READY", 503, f"model state: {state}")
    elif cfg.backend == "openai":
        try:
            backend = OpenAICompatBackend(cfg.openai_base_url, cfg.openai_model)
        except BackendError as exc:
            raise AppError(exc.code, 400, exc.message) from exc
        await backend.aclose()
    else:
        raise AppError("BACKEND_CONFIG", 400, f"unknown agent backend '{cfg.backend}'")


async def _check_start(app: Any) -> None:
    if app.state.train.running:
        raise AppError("AGENT_PAUSED_TRAINING", 423, "the agent is paused while an adapter trains")
    await _check_default_backend(app)
    project_workspace(app.state.settings)  # raises WORKSPACE_INVALID


def _sse(event: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
    if event.get("seq") is not None:
        item["id"] = str(event["seq"])
    return item


@router.post("/agent/runs", status_code=201)
async def create_run(body: AgentRunIn, request: Request) -> dict[str, Any]:
    app = request.app
    await _check_start(app)
    manager = _manager(request)
    mode = Mode(body.mode) if body.mode else None
    with _agent_errors():
        run_id = await manager.start(body.task, mode, max_steps=body.max_steps)
        detail = manager.detail(run_id)
    return {"run_id": run_id, "status": detail["run"]["status"], "mode": detail["run"]["mode"]}


@router.get("/agent/runs")
async def list_runs(request: Request, limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    return {"runs": _manager(request).store.list_runs(limit)}


@router.get("/agent/runs/{run_id}")
async def get_run(run_id: str, request: Request) -> dict[str, Any]:
    _require_run(request, run_id)
    with _agent_errors():
        return _manager(request).detail(run_id)


@router.get("/agent/runs/{run_id}/events")
async def run_events(run_id: str, request: Request, after: int = Query(default=0, ge=0),
                     follow: int = Query(default=1, ge=0, le=1),
                     last_event_id: str | None = Header(default=None, alias="Last-Event-ID")):
    row = _require_run(request, run_id)
    manager = _manager(request)
    if follow == 1:
        start = after
        if last_event_id and last_event_id.isdigit():
            start = int(last_event_id)

        async def stream():
            # Stopping the iteration on client disconnect never cancels the run.
            async for event in manager.stream(run_id, start):
                yield _sse(event)

        return EventSourceResponse(stream())
    events = manager.store.events_after(run_id, after, limit=1000)
    last_seq = events[-1]["seq"] if events else after
    return {"events": events, "status": row["status"], "last_seq": last_seq}


@router.post("/agent/runs/{run_id}/decisions")
async def decide(run_id: str, body: DecisionIn, request: Request) -> dict[str, Any]:
    _require_run(request, run_id)
    manager = _manager(request)
    with _agent_errors():
        action = manager.decide(run_id, body.action_id, DecisionChoice(body.choice),
                                hunks=body.hunks, note=body.note or "")
    return {"action_id": action.id, "status": action.status}


@router.post("/agent/runs/{run_id}/mode")
async def set_mode(run_id: str, body: ModeIn, request: Request) -> dict[str, Any]:
    _require_run(request, run_id)
    with _agent_errors():
        chosen = _manager(request).set_mode(run_id, Mode(body.mode))
    return {"mode": chosen.value}


@router.post("/agent/runs/{run_id}/cancel")
async def cancel_run(run_id: str, request: Request) -> dict[str, Any]:
    _require_run(request, run_id)
    with _agent_errors():
        return {"status": _manager(request).cancel(run_id)}


@router.post("/agent/runs/{run_id}/resume")
async def resume_run(run_id: str, request: Request) -> dict[str, Any]:
    _require_run(request, run_id)
    app = request.app
    await _check_start(app)
    manager = _manager(request)
    with _agent_errors():
        await manager.resume(run_id)
        live = manager.live(run_id)
        status = live.status.value if live is not None else manager.detail(run_id)["run"]["status"]
    return {"run_id": run_id, "status": status}


@router.post("/agent/runs/{run_id}/discard")
async def discard_run(run_id: str, request: Request) -> dict[str, str]:
    _require_run(request, run_id)
    with _agent_errors():
        _manager(request).discard(run_id)
    return {"status": "discarded"}


@router.post("/agent/runs/{run_id}/undo")
async def undo_run(run_id: str, request: Request, body: UndoIn = Body(default_factory=UndoIn)) -> dict[str, Any]:
    _require_run(request, run_id)
    with _agent_errors():
        result = _manager(request).undo(run_id, force=body.force)
    return {"restored": list(result.restored), "removed": list(result.removed),
            "conflicts": list(result.conflicts)}


@router.get("/agent/skills")
async def list_skills(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    try:
        workspace = project_workspace(settings)
    except AppError:
        workspace = None  # built-in and user skills still list without a project
    library = FileSkillLibrary(
        workspace,
        user_dir=Path(settings.agent.skills_user_dir).expanduser() if settings.agent.skills_user_dir else None,
    )
    metas = library.list()
    return {
        "skills": [{"name": m.name, "description": m.description, "when_to_use": m.when_to_use,
                    "origin": m.origin} for m in metas],
        "warnings": list(library.warnings),
    }


@router.get("/agent/settings")
async def agent_settings(request: Request) -> dict[str, Any]:
    cfg = request.app.state.settings.agent
    roles = {}
    for role, spec in role_specs(cfg).items():
        assert isinstance(role, Role)
        label = spec.backend + (f":{spec.model}" if spec.model else "")
        roles[role.value] = label
    return {
        "default_mode": cfg.default_mode,
        "modes": [m.value for m in Mode],
        "roles": roles,
        "commands": {"allow": [list(p) for p in cfg.commands.allow], "ask": [list(p) for p in cfg.commands.ask]},
        "verify_argv": list(cfg.verify_argv),
        "budgets": dataclasses.asdict(budget(cfg)),
        "sandbox": os.path.exists(SANDBOX_EXEC),
    }


@router.get("/agent/audit")
async def audit(request: Request, run_id: str | None = None,
                limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    return {"entries": _manager(request).store.audit_entries(run_id=run_id, limit=limit)}


@router.post("/agent/run")
async def legacy_run(body: AgentRunIn, request: Request):
    """Compatibility route: starts a run and streams its events until it stops."""
    app = request.app
    await _check_start(app)
    manager = _manager(request)
    mode = Mode(body.mode) if body.mode else None
    with _agent_errors():
        run_id = await manager.start(body.task, mode, max_steps=body.max_steps)

    async def stream():
        async for event in manager.stream(run_id, 0):
            yield _sse(event)

    return EventSourceResponse(stream())
