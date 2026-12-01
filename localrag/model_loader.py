"""The single model-load path: prefetch with progress, load the engine, warm the embedder, write the marker.

Used at startup and on model switch or retry (routes_models._load). Never re-raises: failures are recorded
on the tracker and on the engine state, which the UI and /api/health read.
"""
from __future__ import annotations

import asyncio
import logging

from localrag.models_progress import ProgressTracker, get_tracker, prefetch, repos_for
from localrag.offline import write_marker

log = logging.getLogger(__name__)


async def load_with_progress(app, model_id: str | None = None, *, error_prefix: bool = False,
                             tracker: ProgressTracker | None = None) -> None:
    s = app.state.settings
    mid = model_id or s.model.id
    t = get_tracker() if tracker is None else tracker
    try:
        await asyncio.to_thread(prefetch, t, mid, repos_for(mid, s.embedding))
        await app.state.engine.load()
        await asyncio.to_thread(app.state.embedder.embed_query, "warmup")
        write_marker(s.data_dir, mid, s.embedding.id)
        t.set_state("ready")
    except Exception as exc:
        log.exception("model load failed")
        msg = (f"{mid}: {exc}" if error_prefix else str(exc))[:500]
        t.fail(msg)
        app.state.engine.state.state = "error"
        app.state.engine.state.error = msg
