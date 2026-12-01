"""Agent runs (SSE). Phase 1: plan mode, read-only tools, one run per request."""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from localrag.agent import loop
from localrag.agent.backend import Backend, BackendError, EngineBackend, OpenAICompatBackend
from localrag.agent.sandbox import SandboxError, Workspace
from localrag.config import ROOT
from localrag.errors import AppError

router = APIRouter()


class AgentIn(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    mode: Literal["plan", "manual", "auto"] = "plan"
    max_steps: int | None = Field(default=None, ge=1, le=25)


def _make_backend(app: Any) -> Backend:
    s = app.state.settings.agent
    if s.backend == "mlx":
        engine = app.state.engine
        if engine is None or engine.state.state != "ready":
            state = engine.state.state if engine else "unloaded"
            raise AppError("MODEL_NOT_READY", 503, f"model state: {state}")
        return EngineBackend(engine, top_p=app.state.settings.model.top_p)
    if s.backend == "openai":
        try:
            return OpenAICompatBackend(s.openai_base_url, s.openai_model)
        except BackendError as exc:
            raise AppError(exc.code, 400, exc.message) from exc
    raise AppError("BACKEND_CONFIG", 400, f"unknown agent backend '{s.backend}'")


def _workspace(settings: Any) -> Workspace:
    root = Path(settings.agent.project_root) if settings.agent.project_root else ROOT
    try:
        return Workspace(root)
    except SandboxError as exc:
        raise AppError("WORKSPACE_INVALID", 400, str(exc)) from exc


@router.post("/agent/run")
async def agent_run(body: AgentIn, request: Request) -> EventSourceResponse:
    app = request.app
    s = app.state.settings
    mode = loop.Mode(body.mode)
    if mode not in loop.AVAILABLE_MODES:
        raise AppError("MODE_NOT_AVAILABLE", 400, loop.unavailable_message(mode))
    if app.state.train.running:
        raise AppError("AGENT_PAUSED_TRAINING", 423, "the agent is paused while an adapter trains")
    backend = _make_backend(app)
    workspace = _workspace(s)
    cancel = asyncio.Event()
    run_key = f"agent:{uuid.uuid4().hex}"

    async def stream():
        app.state.cancels[run_key] = cancel      # app shutdown sets every event in this dict
        try:
            async for event in loop.run(
                body.task, backend, workspace, mode=mode,
                max_steps=body.max_steps or s.agent.max_steps,
                max_tokens=s.agent.max_tokens, temperature=s.agent.temperature, cancel=cancel,
            ):
                if await request.is_disconnected():
                    cancel.set()
                yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
        finally:
            cancel.set()
            app.state.cancels.pop(run_key, None)
            await backend.aclose()

    return EventSourceResponse(stream())
