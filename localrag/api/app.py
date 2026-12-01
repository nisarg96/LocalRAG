"""FastAPI application factory. Wires settings, DB, engine, embedder, security, routes, and static web UI."""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from localrag import db, model_loader
from localrag.api import routes_chat, routes_feedback, routes_models, routes_pick, routes_progress, routes_sources, routes_train, routes_usage, routes_web
from localrag.config import ROOT, Settings
from localrag.errors import install_handlers
from localrag.ingest.pacing import set_thread_qos
from localrag.llm.engine import FakeEngine, MlxEngine
from localrag.offline import cache_dir_for_embedder
from localrag.train import recipe
from localrag.train.manager import TrainManager
from localrag.rag.embedder import make_embedder
from localrag.security import LocalOnlyMiddleware

NO_CACHE = {"Cache-Control": "no-cache"}  # browsers revalidate, so an app update is never hidden by a stale copy
# Answers are model output rendered as Markdown (raw HTML passes through to DOMPurify). Text from a document or a
# web snippet can steer that output, so the page may load nothing from other origins: an injected
# <img src="https://...?q=..."> or CSS url() would otherwise send chat content off the machine without a click.
# style-src keeps 'unsafe-inline' for style attributes the UI sets; img-src/font-src still bound any CSS url().
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "font-src 'self'; connect-src 'self'; media-src 'none'; object-src 'none'; frame-src 'none'; "
       "base-uri 'none'; form-action 'self'")


class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(NO_CACHE)
        return response

log = logging.getLogger("localrag")
WEB_DIR = ROOT / "web"


def create_app(
    settings: Settings,
    token: str,
    engine: Any | None = None,
    embedder: Any | None = None,
    *,
    load_model: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.migrate(settings.db_path)
        _recover_jobs(settings)
        if app.state.engine is None:
            app.state.engine = MlxEngine(settings.model.id, settings.model.cache_limit_gb)
        if app.state.embedder is None:
            app.state.embedder = make_embedder(settings.embedding, cache_dir=str(cache_dir_for_embedder(settings.data_dir)))
        _register_train_hooks(app, asyncio.get_running_loop())
        if load_model and not isinstance(app.state.engine, FakeEngine):
            # Keep a reference: asyncio holds tasks weakly and may collect a fire-and-forget one mid-run.
            app.state.load_task = asyncio.create_task(_load_model(app))
        yield
        # Stop in-flight generations, indexing and training before the engine thread goes away.
        for event in list(app.state.cancels.values()):
            event.set()
        app.state.train.shutdown()
        app.state.engine.shutdown()
        app.state.index_executor.shutdown(wait=False)

    app = FastAPI(title="LocalRAG", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.token = token
    app.state.engine = engine
    app.state.embedder = embedder
    app.state.cancels = {}          # "msg:<id>" / "job:<id>" -> threading.Event
    app.state.pacers = {}           # job_id -> Pacer (pause/resume, live state)
    app.state.job_progress = {}     # job_id -> latest progress dict
    app.state.current_job_id = None  # set while an index job holds the heavy-job slot
    app.state.index_lock = asyncio.Lock()
    app.state.heavy = threading.Lock()   # one heavy job (index or train) at a time
    # Index jobs run on their own thread at a lower QoS (utility by default). Its own pool, so the lowered
    # QoS never leaks into the default executor that chat retrieval uses.
    app.state.index_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="localrag-index",
                                                  initializer=set_thread_qos, initargs=(settings.ingest.index_qos,))
    app.state.background = set()  # set[asyncio.Task]: strong refs to fire-and-forget tasks (asyncio holds them weakly)
    app.state.train = TrainManager(settings, app.state.heavy)
    app.state.web_session_granted = False  # web permission "session": in memory, ends when the server stops
    app.state.web_client_factory = None    # tests inject an httpx client factory; None uses the real client
    install_handlers(app)
    app.add_middleware(LocalOnlyMiddleware, token=token, port=settings.server.port)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        st = app.state.engine.state if app.state.engine else None
        return {
            "status": "ok",
            "model": {
                "id": settings.model.id,
                "state": st.state if st else "unloaded",
                "error": st.error if st else None,
                "adapter": st.adapter if st else None,
                "peak_mem_gb": st.peak_mem_gb if st else 0.0,
            },
            "busy": {
                "generation": any(k.startswith("msg:") for k in app.state.cancels),
                "job_id": app.state.current_job_id,
            },
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return settings.model_dump()

    app.include_router(routes_sources.router, prefix="/api")
    app.include_router(routes_chat.router, prefix="/api")
    app.include_router(routes_feedback.router, prefix="/api")
    app.include_router(routes_train.router, prefix="/api")
    app.include_router(routes_usage.router, prefix="/api")
    app.include_router(routes_pick.router, prefix="/api")
    app.include_router(routes_models.router, prefix="/api")
    app.include_router(routes_progress.router, prefix="/api")
    app.include_router(routes_web.router, prefix="/api")

    # Static UI. Assets under /static; /api is never served here.
    app.mount("/static", _NoCacheStaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={**NO_CACHE, "Content-Security-Policy": CSP})

    return app


def _register_train_hooks(app: FastAPI, loop: asyncio.AbstractEventLoop) -> None:
    """Training loads its own copy of the model (and probe subprocesses load more), so the chat model is released
    while a job runs when config says so, and loaded again with the active adapter once the job ends."""
    settings = app.state.settings

    def before() -> bool:
        if not recipe.should_unload(settings) or app.state.engine.state.state != "ready":
            return False
        asyncio.run_coroutine_threadsafe(app.state.engine.unload(), loop).result(timeout=120)
        return True

    def after(unloaded: bool) -> None:
        if not unloaded:
            return
        row = db.connect(settings.db_path).execute("SELECT version, path FROM adapters WHERE is_active = 1").fetchone()
        try:
            asyncio.run_coroutine_threadsafe(
                app.state.engine.load(adapter_path=row["path"] if row else None,
                                      adapter=row["version"] if row else None), loop).result(timeout=1800)
        except Exception:  # the engine is left in state "error", and the model panel can retry
            log.exception("could not reload the chat model after training")

    app.state.train.set_engine_hooks(before, after)


def _recover_jobs(settings: Settings) -> None:
    """Jobs left running by a previous process are marked interrupted."""
    conn = db.connect(settings.db_path)
    conn.execute("UPDATE jobs SET status='interrupted', finished_at=datetime('now') "
                 "WHERE status IN ('queued','running')")
    conn.execute("UPDATE sources SET state = CASE WHEN last_indexed_at IS NULL THEN 'new' ELSE 'ready' END "
                 "WHERE state = 'indexing'")
    conn.execute("UPDATE messages SET status='error', error='interrupted' WHERE status='streaming'")
    conn.execute("UPDATE adapters SET status='failed', error='interrupted' WHERE status IN ('training','evaluating')")


async def _load_model(app: FastAPI) -> None:
    # Downloads (with progress in /api/models/progress), loads the model, warms the embedder, writes the marker.
    # Errors are recorded on the tracker and on engine.state (surfaced through /api/health); never raised.
    await model_loader.load_with_progress(app)
