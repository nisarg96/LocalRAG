"""Sources, indexing jobs."""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from localrag import db
from localrag.config import ROOT
from localrag.errors import AppError
from localrag.ingest.pacing import Pacer
from localrag.ingest.pipeline import JobCancelled, index_source
from localrag.security import is_forbidden_source
from localrag.util import now_iso

log = logging.getLogger("localrag.jobs")
router = APIRouter()


class SourceIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    index_now: bool = True


class IndexIn(BaseModel):
    source_ids: list[int] | None = None


def _conn(request: Request):
    return db.connect(request.app.state.settings.db_path)


@router.get("/sources")
def list_sources(request: Request) -> list[dict[str, Any]]:
    rows = _conn(request).execute(
        "SELECT s.id, s.path, s.kind, s.enabled, s.state, s.last_indexed_at, "
        "(SELECT COUNT(*) FROM documents d WHERE d.source_id = s.id) AS doc_count, "
        "(SELECT COALESCE(SUM(d.chunk_count), 0) FROM documents d WHERE d.source_id = s.id) AS chunk_count, "
        "(SELECT COUNT(*) FROM documents d WHERE d.source_id = s.id AND d.status = 'error') AS error_count "
        "FROM sources s WHERE s.path NOT LIKE 'localrag://%' ORDER BY s.id"
    ).fetchall()
    return [dict(r) for r in rows]


@router.post("/sources", status_code=201)
async def add_source(body: SourceIn, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    conn = _conn(request)
    path = Path(body.path).expanduser()
    if not path.exists():
        raise AppError("BAD_PATH", 400, "path does not exist")
    real = str(path.resolve())
    reason = is_forbidden_source(real, str(settings.data_dir), str(ROOT))
    if reason:
        raise AppError("BAD_PATH", 400, reason)
    # Overlapping sources would share documents (uri is unique), so one would prune the other's files.
    new = Path(real)
    for row in conn.execute("SELECT id, path FROM sources").fetchall():
        existing = Path(row["path"])
        if new == existing:
            raise AppError("ALREADY_EXISTS", 409, "this folder is already a source",
                           {"source_id": row["id"], "path": row["path"]})
        if new.is_relative_to(existing) or existing.is_relative_to(new):
            raise AppError("ALREADY_EXISTS", 409,
                           "overlaps an existing source; remove it first or add a non-overlapping folder",
                           {"source_id": row["id"], "path": row["path"]})
    kind = "dir" if path.is_dir() else "file"
    cur = conn.execute(
        "INSERT INTO sources(path, kind, include_json, exclude_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (real, kind, json.dumps(body.include), json.dumps(body.exclude), now_iso()),
    )
    source_id = cur.lastrowid
    job_id = None
    if body.index_now:
        try:
            job_id = await start_index_job(request.app, [source_id])
        except AppError:
            # The add and its first index are one action: a refused start must not leave a half-added source.
            conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
            raise
    row = conn.execute("SELECT id, path, kind, enabled, state FROM sources WHERE id = ?", (source_id,)).fetchone()
    return {"source": dict(row), "job_id": job_id}


def path_is_builtin(conn, source_id: int) -> bool:
    row = conn.execute("SELECT path FROM sources WHERE id = ?", (source_id,)).fetchone()
    return bool(row) and row["path"].startswith("localrag://")


@router.delete("/sources/{source_id}", status_code=204)
def delete_source(source_id: int, request: Request) -> Response:
    # Deleting cascades to documents and vectors, so it must not run while an index job is writing.
    conn = _conn(request)
    if path_is_builtin(conn, source_id):
        raise AppError("VALIDATION", 400, "the built-in corrections source cannot be removed")
    busy = request.app.state.heavy.locked() or conn.execute(
        "SELECT 1 FROM jobs WHERE status IN ('queued','running') LIMIT 1").fetchone()
    if busy:
        raise AppError("JOB_RUNNING", 409, "an index job is running; try again when it finishes")
    cur = conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
    if cur.rowcount == 0:
        raise AppError("NOT_FOUND", 404, "source not found")
    return Response(status_code=204)


@router.post("/index", status_code=202)
async def start_index(body: IndexIn, request: Request) -> dict[str, Any]:
    job_id = await start_index_job(request.app, body.source_ids)
    return {"job_id": job_id}


@router.get("/jobs/{job_id}")
def get_job(job_id: int, request: Request) -> dict[str, Any]:
    row = _conn(request).execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise AppError("NOT_FOUND", 404, "job not found")
    job = dict(row)
    live = request.app.state.job_progress.get(job_id)
    pacer = request.app.state.pacers.get(job_id)
    if live is not None and pacer is not None:
        live = {**live, "state": pacer.state if not pacer.paused else "paused"}
    job["live_progress"] = live
    return job


@router.post("/jobs/{job_id}/cancel", status_code=202)
def cancel_job(job_id: int, request: Request) -> dict[str, Any]:
    event = request.app.state.cancels.get(f"job:{job_id}")
    if event is None:
        raise AppError("NOT_FOUND", 404, "job is not running")
    event.set()
    return {"job_id": job_id, "cancelling": True}


@router.post("/jobs/{job_id}/pause", status_code=202)
def pause_job(job_id: int, request: Request) -> dict[str, Any]:
    _pacer(request, job_id).pause()
    return {"job_id": job_id, "paused": True}


@router.post("/jobs/{job_id}/resume", status_code=202)
def resume_job(job_id: int, request: Request) -> dict[str, Any]:
    _pacer(request, job_id).resume()
    return {"job_id": job_id, "paused": False}


def _pacer(request: Request, job_id: int) -> Pacer:
    pacer = request.app.state.pacers.get(job_id)
    if pacer is None:
        raise AppError("NOT_FOUND", 404, "job is not running")
    return pacer


def _chat_generating(app) -> bool:
    # Called from the index thread; tuple() copies the keys in one step so a concurrent insert cannot break it.
    return any(k.startswith("msg:") for k in tuple(app.state.cancels))


async def start_index_job(app, source_ids: list[int] | None) -> int:
    """Create an index job and run it in the background. One heavy job at a time."""
    conn = db.connect(app.state.settings.db_path)
    if source_ids is not None:
        for sid in source_ids:
            if not conn.execute("SELECT 1 FROM sources WHERE id = ?", (sid,)).fetchone():
                raise AppError("NOT_FOUND", 404, f"source {sid} not found")
            if path_is_builtin(conn, sid):
                raise AppError("VALIDATION", 400, "the built-in corrections source is not indexed from disk")
    # Reserve the heavy-job slot synchronously; released when the index task finishes.
    if not app.state.heavy.acquire(blocking=False):
        raise AppError("JOB_RUNNING", 409, "another heavy job is running")
    try:
        cur = conn.execute(
            "INSERT INTO jobs(kind, status, params_json, created_at) VALUES ('index', 'queued', ?, ?)",
            (json.dumps({"source_ids": source_ids}), now_iso()),
        )
    except BaseException:
        app.state.heavy.release()
        raise
    job_id = cur.lastrowid
    cancel = threading.Event()
    app.state.cancels[f"job:{job_id}"] = cancel
    # Chat has priority: the job waits while an answer is being generated, so tokens stream at full speed.
    app.state.pacers[job_id] = Pacer(duty=app.state.settings.ingest.index_duty, cancel=cancel,
                                     yield_to=functools.partial(_chat_generating, app))
    task = asyncio.create_task(_run_index_job(app, job_id, source_ids, cancel))
    app.state.background.add(task)  # held until done; a collected task would leave the job 'running' forever
    task.add_done_callback(app.state.background.discard)
    return job_id


async def _run_index_job(app, job_id: int, source_ids: list[int] | None, cancel: threading.Event) -> None:
    settings = app.state.settings
    conn = db.connect(settings.db_path)
    async with app.state.index_lock:
        summary: dict[str, Any] = {}
        status, error = "succeeded", None

        def progress(p: dict[str, Any]) -> None:
            app.state.job_progress[job_id] = p

        try:
            app.state.current_job_id = job_id
            conn.execute("UPDATE jobs SET status='running', started_at=? WHERE id=?", (now_iso(), job_id))
            # None means every enabled source; an explicit empty list means none.
            ids = source_ids if source_ids is not None else [r["id"] for r in conn.execute("SELECT id FROM sources WHERE enabled = 1 AND path NOT LIKE 'localrag://%'")]
            loop = asyncio.get_running_loop()
            for sid in ids:
                summary[str(sid)] = await loop.run_in_executor(app.state.index_executor, functools.partial(
                    index_source, settings, sid, app.state.embedder, job_id, cancel, progress,
                    pacer=app.state.pacers[job_id]))
        except JobCancelled:
            status = "cancelled"
        except Exception as exc:  # noqa: BLE001 - recorded on the job row
            log.exception("index job %s failed", job_id)
            status, error = "failed", f"{type(exc).__name__}: {exc}"[:500]
        finally:
            try:
                conn.execute(
                    "UPDATE jobs SET status=?, error=?, progress_json=?, finished_at=? WHERE id=?",
                    (status, error, json.dumps(summary), now_iso(), job_id),
                )
            finally:
                app.state.cancels.pop(f"job:{job_id}", None)
                app.state.pacers.pop(job_id, None)
                app.state.job_progress.pop(job_id, None)
                app.state.current_job_id = None
                app.state.heavy.release()
