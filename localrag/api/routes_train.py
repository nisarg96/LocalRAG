"""Training and adapter endpoints."""
from __future__ import annotations

import shutil
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from localrag import db
from localrag.api import routes_models
from localrag.errors import AppError
from localrag.train.manager import adapters_dir

router = APIRouter()


class ActivateIn(BaseModel):
    version: str | None = None  # null = base model


def _gate_info(row) -> dict[str, Any]:
    import json

    metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
    return {"best_val_loss": metrics.get("final_val_loss"), "base_val_loss": metrics.get("base_val_loss"),
            "gate": metrics.get("gate")}


@router.get("/train/preview")
def train_preview(request: Request) -> dict[str, Any]:
    mgr = request.app.state.train
    data = mgr.preview()
    from localrag.train.recipe import profile_for

    prof = profile_for(request.app.state.settings)
    data["profile"] = {"num_layers": prof.num_layers, "max_seq_length": prof.max_seq_length, "rank": prof.rank}
    data["dropped_too_long"] = data["counts"].get("dropped_too_long", 0)
    data["thresholds"] = {
        "style_corrections": request.app.state.settings.feedback.min_style_corrections,
        "examples": request.app.state.settings.feedback.min_user_examples,
        "valid": request.app.state.settings.feedback.min_valid_examples,
    }
    return data


@router.post("/train", status_code=202)
def start_train(request: Request) -> dict[str, Any]:
    app = request.app
    mgr = app.state.train
    try:
        job_id, version = mgr.start()
    except ValueError as exc:
        raise AppError("INSUFFICIENT_DATA", 422, str(exc)) from exc
    except RuntimeError as exc:
        raise AppError("JOB_RUNNING", 409, str(exc)) from exc
    return {"job_id": job_id, "version": version}


@router.get("/train/status")
def train_status(request: Request) -> dict[str, Any]:
    mgr = request.app.state.train
    state = dict(mgr.state)
    state.pop("val_history", None)
    state["running"] = mgr.running
    return state


@router.post("/train/cancel", status_code=202)
def cancel_train(request: Request) -> dict[str, Any]:
    if not request.app.state.train.cancel():
        raise AppError("NOT_FOUND", 404, "no training job is running")
    return {"cancelling": True}


@router.get("/adapters")
def list_adapters(request: Request) -> dict[str, Any]:
    conn = db.connect(request.app.state.settings.db_path)
    rows = conn.execute("SELECT * FROM adapters ORDER BY id").fetchall()
    active = next((r["version"] for r in rows if r["is_active"]), None)
    settings = request.app.state.settings
    items = [{
        "version": "v000", "status": "base", "base_model": settings.model.id, "compatible": True,
        "created_at": None, "n_train": None, "metrics": {}, "active": active is None,
    }]
    for r in rows:
        items.append({
            "version": r["version"], "status": r["status"], "base_model": r["base_model"],
            "compatible": r["base_model"] == settings.model.id, "created_at": r["created_at"],
            "n_train": r["n_train"], "metrics": _gate_info(r), "active": bool(r["is_active"]),
            "error": r["error"],
        })
    return {"active": active or "v000", "items": items}


@router.post("/adapters/activate")
async def activate(body: ActivateIn, request: Request) -> dict[str, Any]:
    app = request.app
    s = app.state.settings
    if app.state.train.running:
        raise AppError("JOB_RUNNING", 409, "cannot switch adapters during training")
    reason = routes_models._busy(app)
    if reason:
        raise AppError("JOB_RUNNING", 409, f"cannot switch adapters: {reason}")
    conn = db.connect(s.db_path)
    previous = conn.execute("SELECT version, path FROM adapters WHERE is_active = 1").fetchone()
    if body.version is None:
        path = None
        target = None
    else:
        row = conn.execute("SELECT * FROM adapters WHERE version = ?", (body.version,)).fetchone()
        if row is None:
            raise AppError("NOT_FOUND", 404, "adapter not found")
        if row["status"] not in ("ready", "rejected"):
            raise AppError("VALIDATION", 400, f"adapter is {row['status']}; only trained adapters can be activated")
        if row["base_model"] != s.model.id:
            raise AppError("ADAPTER_INCOMPATIBLE", 409, "adapter was trained on a different base model")
        path, target = row["path"], body.version
    try:
        await app.state.engine.load(adapter_path=path, adapter=target)
    except Exception as exc:
        # Keep the chat usable: reload the previously active adapter, else the base model, and make the
        # active flag match what the engine now serves.
        restored = False
        if previous is not None:
            try:
                await app.state.engine.load(adapter_path=previous["path"], adapter=previous["version"])
                restored = True
            except Exception:  # noqa: BLE001
                pass
        if not restored:
            try:
                await app.state.engine.load(adapter_path=None, adapter=None)
            except Exception:  # noqa: BLE001
                pass
            conn.execute("UPDATE adapters SET is_active = 0 WHERE is_active = 1")
        if target:
            conn.execute("UPDATE adapters SET status='failed', error=? WHERE version=?",
                         (str(exc)[:300], target))
        raise AppError("MODEL_NOT_READY", 503, f"could not load adapter: {exc}"[:300]) from exc
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("UPDATE adapters SET is_active = 0 WHERE is_active = 1")
        if target:
            conn.execute("UPDATE adapters SET is_active = 1 WHERE version = ?", (target,))
        conn.execute("COMMIT")
    except Exception:
        # Leave no open transaction on this thread's connection; the next BEGIN would fail otherwise.
        conn.execute("ROLLBACK")
        raise
    return {"active": target or "v000", "previous": previous["version"] if previous else "v000"}


@router.delete("/adapters/{version}", status_code=204)
def delete_adapter(version: str, request: Request) -> Response:
    app = request.app
    if app.state.train.running:
        raise AppError("JOB_RUNNING", 409, "cannot delete during training")
    conn = db.connect(app.state.settings.db_path)
    row = conn.execute("SELECT * FROM adapters WHERE version = ?", (version,)).fetchone()
    if row is None:
        raise AppError("NOT_FOUND", 404, "adapter not found")
    if row["is_active"]:
        raise AppError("VALIDATION", 400, "deactivate the adapter before deleting it")
    conn.execute("DELETE FROM adapters WHERE version = ?", (version,))
    shutil.rmtree(adapters_dir(app.state.settings) / version, ignore_errors=True)
    return Response(status_code=204)
