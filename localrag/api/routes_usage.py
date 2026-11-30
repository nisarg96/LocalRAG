"""Token usage analysis endpoint."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from localrag import db, usage

router = APIRouter()


@router.get("/usage")
def get_usage(request: Request, days: int = Query(default=7, ge=1, le=365)) -> dict[str, Any]:
    s = request.app.state.settings
    conn = db.connect(s.db_path)
    return usage.summary(conn, days, s.model.context_window)
