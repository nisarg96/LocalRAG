"""Local model selector: list models and switch the base model.

Switching reloads the engine in the background (a first download can take minutes; /api/health shows the
state). Adapters belong to one base model, so the active adapter is cleared on a switch. The choice is saved
to data/config.local.yaml so it survives restarts.
"""
from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import yaml
from fastapi import APIRouter, Request
from pydantic import BaseModel

from localrag import db, model_loader, models
from localrag.config import LOCAL_FILE
from localrag.errors import AppError
from localrag.models_progress import get_tracker

router = APIRouter()
MODEL_ID = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


class SelectIn(BaseModel):
    model_id: str


def _busy(app) -> str | None:
    # A download started at startup must finish before a switch or retry: both would otherwise move the
    # shared progress tracker through an invalid transition while its download thread is still writing.
    state = get_tracker().snapshot().state
    if state in ("queued", "downloading", "verifying"):
        return "a model download is in progress"
    if state == "loading":  # a second load would race engine.load() and fail the tracker (loading -> queued)
        return "a model is loading"
    if app.state.train.running:
        return "training is running"
    if app.state.heavy.locked():
        return "indexing is running"
    if any(k.startswith("msg:") for k in app.state.cancels):
        return "a reply is being generated"
    return None


def _save_choice(model_id: str, context_window: int) -> None:
    data: dict[str, Any] = {}
    if LOCAL_FILE.exists():
        data = yaml.safe_load(LOCAL_FILE.read_text(encoding="utf-8")) or {}
    data.setdefault("model", {})
    data["model"]["id"] = model_id
    data["model"]["context_window"] = context_window
    LOCAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOCAL_FILE.with_name(LOCAL_FILE.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(yaml.safe_dump(data, sort_keys=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, LOCAL_FILE)   # atomic: readers see the old file or the new one, never a partial one
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@router.get("/models")
def list_models(request: Request) -> dict[str, Any]:
    current = request.app.state.settings.model.id
    st = request.app.state.engine.state
    return {"current": current, "state": st.state, "options": models.options(current)}


@router.post("/models/select", status_code=202)
async def select_model(body: SelectIn, request: Request) -> dict[str, Any]:
    app = request.app
    s = app.state.settings
    if not MODEL_ID.match(body.model_id):
        raise AppError("VALIDATION", 400, "model id must look like org/name")
    if body.model_id == s.model.id and app.state.engine.state.state == "ready":
        return {"model": body.model_id, "state": "ready", "changed": False}
    reason = _busy(app)
    if reason:
        raise AppError("JOB_RUNNING", 409, f"cannot switch models: {reason}")
    option = next((m for m in models.options(s.model.id) if m["id"] == body.model_id), None)
    context_window = option["context_window"] if option else s.model.context_window
    # persist first: if saving fails, nothing has changed yet
    _save_choice(body.model_id, context_window)

    # Adapters trained on another base do not apply: deactivate, then switch.
    conn = db.connect(s.db_path)
    conn.execute("UPDATE adapters SET is_active = 0 WHERE is_active = 1")
    s.model.id = body.model_id
    s.model.context_window = context_window
    app.state.engine.model_id = body.model_id
    task = asyncio.create_task(_load(app, body.model_id))
    app.state.background.add(task)  # strong ref until done (asyncio holds tasks weakly)
    task.add_done_callback(app.state.background.discard)
    return {"model": body.model_id, "state": "loading", "changed": True}


async def _load(app, model_id: str) -> None:
    # load_with_progress never raises: failures land on the progress tracker and the engine state.
    if models.is_cached(model_id):
        await model_loader.load_with_progress(app, model_id, error_prefix=True)
    else:
        with models.allow_download():
            await model_loader.load_with_progress(app, model_id, error_prefix=True)
