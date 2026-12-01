"""Model download progress (polled by the web UI) and retry after a failed download or load."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request

from localrag.api import routes_models
from localrag.errors import AppError
from localrag.models_progress import get_tracker

router = APIRouter()


@router.get("/models/progress")
def get_progress() -> dict[str, Any]:
    return get_tracker().snapshot().to_dict()


@router.post("/models/progress/retry", status_code=202)
async def retry(request: Request) -> dict[str, Any]:
    app = request.app
    reason = routes_models._busy(app)
    if reason:
        raise AppError("JOB_RUNNING", 409, f"cannot retry: {reason}")
    if get_tracker().snapshot().state != "error" and app.state.engine.state.state != "error":
        raise AppError("NOT_FAILED", 409, "nothing to retry: the model has not failed")
    model_id = app.state.settings.model.id
    # Unlike /models/select, a retry keeps the saved model choice and the active adapter.
    task = asyncio.create_task(routes_models._load(app, model_id))
    app.state.background.add(task)  # strong ref until done (asyncio holds tasks weakly)
    task.add_done_callback(app.state.background.discard)
    return {"state": "queued", "model": model_id}
