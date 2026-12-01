"""Model backends for the agent. One call in, one complete reply out (complete) or deltas as they arrive (stream).

- EngineBackend: the in-process MLX engine (default; nothing leaves the machine).
- OpenAICompatBackend: a local OpenAI-compatible server (Ollama, LM Studio, llama.cpp). Loopback only.
  Hosted providers are not enabled: a non-loopback host is refused at construction.
"""
from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from localrag.rag.chunker import estimate_tokens

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class BackendError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class Backend(Protocol):
    name: str

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> str: ...

    async def aclose(self) -> None: ...


class EngineBackend:
    name = "mlx"

    def __init__(self, engine: Any, top_p: float = 0.9):
        self.engine = engine
        self.top_p = top_p

    @property
    def label(self) -> str:
        return f"mlx:{getattr(self.engine, 'model_id', '')}"

    async def stream(self, messages: list[dict[str, str]], *, max_tokens: int,
                     temperature: float) -> AsyncIterator[str]:
        cancel = threading.Event()
        try:
            token_q, done = await self.engine.generate(messages, max_tokens=max_tokens, temperature=temperature,
                                                       top_p=self.top_p, cancel=cancel)
            while True:
                tok = await token_q.get()
                if tok is None:
                    break
                yield tok
            await done
        except (asyncio.CancelledError, GeneratorExit):
            cancel.set()
            raise
        except BackendError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported as a backend error
            cancel.set()
            raise BackendError("BACKEND_FAILED", str(exc)[:300]) from exc

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> str:
        parts = [tok async for tok in self.stream(messages, max_tokens=max_tokens, temperature=temperature)]
        return "".join(parts)

    def count_tokens(self, text: str) -> int:
        counter = getattr(self.engine, "count_tokens", None)
        if callable(counter):
            return counter(text)
        return estimate_tokens(text)

    async def aclose(self) -> None:
        return None


class OpenAICompatBackend:
    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, *, timeout: float = 180.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise BackendError("BACKEND_CONFIG", "the backend URL must be http(s)://host:port/v1")
        if parts.hostname not in LOCAL_HOSTS:
            raise BackendError("BACKEND_NOT_LOCAL",
                               "only local backends are enabled; hosted providers are not available yet")
        if not model.strip():
            raise BackendError("BACKEND_CONFIG", "a model name is required for this backend")
        self.base = base_url.rstrip("/")
        self.model = model
        self.label = f"openai:{model}"
        self.client = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> str:
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature, "stream": False}
        try:
            resp = await self.client.post(f"{self.base}/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise BackendError("BACKEND_UNREACHABLE", f"could not reach the local backend: {type(exc).__name__}") from exc
        if resp.status_code != 200:
            raise BackendError("BACKEND_ERROR", f"the local backend answered HTTP {resp.status_code}")
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendError("BACKEND_BAD_RESPONSE", "the local backend sent an unexpected response") from exc
        return content or ""

    async def stream(self, messages: list[dict[str, str]], *, max_tokens: int,
                     temperature: float) -> AsyncIterator[str]:
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature, "stream": True}
        try:
            async with self.client.stream("POST", f"{self.base}/chat/completions", json=payload) as resp:
                if resp.status_code != 200:
                    raise BackendError("BACKEND_ERROR", f"the local backend answered HTTP {resp.status_code}")
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        piece = json.loads(data)["choices"][0]["delta"].get("content")
                    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                        raise BackendError("BACKEND_BAD_RESPONSE",
                                           "the local backend sent an unexpected response") from exc
                    if piece:
                        yield piece
        except httpx.HTTPError as exc:
            raise BackendError("BACKEND_UNREACHABLE", f"could not reach the local backend: {type(exc).__name__}") from exc

    def count_tokens(self, text: str) -> int:
        return estimate_tokens(text)

    async def aclose(self) -> None:
        await self.client.aclose()


async def collect(backend: Any, messages: list[dict[str, str]], *, max_tokens: int, temperature: float,
                  on_delta: Callable[[str], Awaitable[None]] | None = None) -> str:
    """Return the full reply. Uses backend.stream when the object has it (on_delta per chunk), else backend.complete."""
    stream = getattr(backend, "stream", None)
    if stream is None:
        return await backend.complete(messages, max_tokens=max_tokens, temperature=temperature)
    parts: list[str] = []
    async for piece in stream(messages, max_tokens=max_tokens, temperature=temperature):
        parts.append(piece)
        if on_delta is not None:
            await on_delta(piece)
    return "".join(parts)
