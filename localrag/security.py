"""Local-only access control.

- Host header must be loopback (blocks DNS rebinding).
- /api/* requires the per-launch token in X-LocalRAG-Token (blocks other web pages;
  a custom header forces a CORS preflight that is never approved, since no CORS is configured).
"""
from __future__ import annotations

import hmac
import secrets
import sys

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
TOKEN_HEADER = b"x-localrag-token"
CREDENTIAL_DIRS = ("~/.ssh", "~/.gnupg", "~/.aws", "~/Library/Keychains")


def new_token() -> str:
    return secrets.token_urlsafe(32)


class LocalOnlyMiddleware:
    def __init__(self, app: ASGIApp, token: str, port: int):
        self.app = app
        self.token = token.encode("utf-8")
        self.allowed_hosts = {f"{h}:{port}" for h in ALLOWED_HOSTS} | ALLOWED_HOSTS

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        host = headers.get(b"host", b"").decode("latin-1")
        if host not in self.allowed_hosts:
            await self._deny(scope, receive, send, "BAD_HOST")
            return
        path: str = scope.get("path", "")
        # Compare bytes: compare_digest raises TypeError on non-ASCII str input.
        if path.startswith("/api/") and not hmac.compare_digest(headers.get(TOKEN_HEADER, b""), self.token):
            await self._deny(scope, receive, send, "BAD_TOKEN")
            return
        await self.app(scope, receive, send)

    async def _deny(self, scope: Scope, receive: Receive, send: Send, code: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        resp = JSONResponse({"error": {"code": code, "message": "forbidden", "details": {}}}, status_code=403)
        await resp(scope, receive, send)


def _comparable(path: str) -> str:
    """Resolve a path for comparison. macOS (APFS) is case-insensitive by default, so casefold there."""
    import os

    norm = os.path.normcase(os.path.realpath(path))
    if sys.platform == "darwin":
        norm = norm.casefold()
    return norm


def is_forbidden_source(path: str, data_dir: str, project_root: str) -> str | None:
    """Return a reason string if a path must not be indexed; None if allowed."""
    import os

    real = _comparable(path)
    if real == _comparable("/"):
        return "filesystem root cannot be a source"
    if real == _comparable(data_dir) or real.startswith(_comparable(data_dir) + os.sep):
        return "the app data directory cannot be a source"
    if real == _comparable(project_root):
        return "the app project directory cannot be a source"
    for d in CREDENTIAL_DIRS:
        cred = _comparable(os.path.expanduser(d))
        if real == cred or real.startswith(cred + os.sep):
            return "credential folders (.ssh, .gnupg, .aws, Keychains) cannot be a source"
    return None
