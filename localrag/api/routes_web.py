"""Web lookup settings (policy, revoke) and the audit log of outbound search requests."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from localrag import db
from localrag.web import store

router = APIRouter()


class WebSettingsIn(BaseModel):
    policy: Literal["ask", "always", "never"]


def _settings(request: Request) -> dict[str, Any]:
    conn = db.connect(request.app.state.settings.db_path)
    return {"policy": store.get_policy(conn), "session_granted": bool(request.app.state.web_session_granted)}


@router.get("/web/settings")
def get_web_settings(request: Request) -> dict[str, Any]:
    return _settings(request)


@router.put("/web/settings")
def put_web_settings(body: WebSettingsIn, request: Request) -> dict[str, Any]:
    """Changing the policy also ends a session grant, so a new choice is never overridden by an older one."""
    store.set_policy(db.connect(request.app.state.settings.db_path), body.policy)
    request.app.state.web_session_granted = False
    return _settings(request)


@router.delete("/web/permission")
def revoke_web_permission(request: Request) -> dict[str, Any]:
    """Revoke standing permission: 'always' goes back to 'ask', and the session grant ends. 'never' stays."""
    conn = db.connect(request.app.state.settings.db_path)
    if store.get_policy(conn) == "always":
        store.set_policy(conn, "ask")
    request.app.state.web_session_granted = False
    return _settings(request)


@router.get("/web/log")
def web_log(request: Request) -> list[dict[str, Any]]:
    """The last 100 search requests sent to the web, newest first. Stored locally only."""
    return store.recent_requests(db.connect(request.app.state.settings.db_path))
