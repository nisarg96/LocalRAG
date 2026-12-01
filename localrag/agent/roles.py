"""Model roles: which backend each agent role uses, and the gate that serialises local model swaps."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from localrag import models
from localrag.agent.backend import Backend, BackendError, EngineBackend, OpenAICompatBackend
from localrag.agent.contracts import AgentError, Emit, Role, RoleSpec, make_event
from localrag.rag.chunker import estimate_tokens

ROLE_ORDER: tuple[Role, ...] = (Role.PLANNER, Role.EXPLORER, Role.EDITOR, Role.REVIEWER)

_FALLBACK_CODES = ("BACKEND_NOT_LOCAL", "BACKEND_CONFIG")


class MlxGate:
    """Holders of the same model share the engine. A swap waits until no other model is held."""

    def __init__(self, engine: Any, *, busy: Callable[[], bool] = lambda: False,
                 on_swap: Callable[[str], None] | None = None, on_restore: Callable[[], None] | None = None):
        self.engine = engine
        self._busy = busy
        self._on_swap = on_swap
        self._on_restore = on_restore
        self._cond = asyncio.Condition()
        self._holders = 0
        self.swaps = 0

    @property
    def current_model(self) -> str:
        return self.engine.model_id

    @asynccontextmanager
    async def hold(self, model_id: str) -> AsyncIterator[bool]:
        swapped = False
        async with self._cond:
            await self._cond.wait_for(lambda: self._holders == 0 or self.engine.model_id == model_id)
            if self.engine.model_id != model_id:
                if self._busy():
                    raise AgentError("MODEL_BORROWED", "the local model is in use by the chat; try again when it is idle")
                self.engine.model_id = model_id
                await self.engine.load(adapter_path=None, adapter=None)
                self.swaps += 1
                swapped = True
                if self._on_swap is not None:
                    self._on_swap(model_id)
            self._holders += 1
        try:
            yield swapped
        finally:
            async with self._cond:
                self._holders -= 1
                self._cond.notify_all()

    async def restore(self, model_id: str) -> bool:
        async with self._cond:
            await self._cond.wait_for(lambda: self._holders == 0)
            if self.engine.model_id == model_id:
                return False
            self.engine.model_id = model_id
            await self.engine.load(adapter_path=None, adapter=None)
            self.swaps += 1
            if self._on_restore is not None:
                self._on_restore()
            return True


class RoleRouter:
    """Implements contracts.ModelProvider."""

    def __init__(self, specs: dict[Role, RoleSpec], *, engine: Any, gate: MlxGate, default: RoleSpec,
                 top_p: float = 0.9, openai_base_url: str = "", openai_model: str = "",
                 allow_mlx_swap: bool = False,
                 is_cached: Callable[[str], bool] = models.is_cached,
                 backend_factory: Callable[[RoleSpec], Backend] | None = None):
        self.specs = dict(specs)
        self.engine = engine
        self.gate = gate
        self.default = default
        self.top_p = top_p
        self.openai_base_url = openai_base_url
        self.openai_model = openai_model
        self.allow_mlx_swap = allow_mlx_swap
        self.is_cached = is_cached
        self.backend_factory = backend_factory
        self._home = getattr(engine, "model_id", "")
        self._mlx_seen: set[str] = set()
        self._serial_noticed = False

    def resolve(self, role: Role) -> tuple[RoleSpec, str | None]:
        """Return (effective spec, notice message or None). Pure apart from is_cached."""
        spec = self.specs.get(role)
        if spec is None:
            return self.default, None
        if spec.backend == "mlx":
            loaded = self.engine.model_id
            if spec.model in ("", loaded):
                return spec, None
            if self.allow_mlx_swap and self.is_cached(spec.model):
                return spec, None
            if spec.fallback == "default":
                return self.default, (f"{role.value} needs the local model {spec.model!r}, which is not available "
                                      "here; using the default model")
            raise AgentError("BACKEND_CONFIG", f"the local model {spec.model!r} is not available for {role.value}")
        return spec, None

    def _make_openai(self, spec: RoleSpec) -> Backend:
        if self.backend_factory is not None:
            return self.backend_factory(spec)
        return OpenAICompatBackend(spec.base_url or self.openai_base_url, spec.model or self.openai_model)

    @asynccontextmanager
    async def use(self, role: Role, emit: Emit) -> AsyncIterator[Backend]:
        spec, notice = self.resolve(role)
        if notice is not None:
            await emit(make_event("notice", code="ROLE_FALLBACK", message=notice))
        if spec.backend == "openai":
            try:
                backend = self._make_openai(spec)
            except BackendError as exc:
                if spec.fallback != "default" or exc.code not in _FALLBACK_CODES or self.default.backend == "openai":
                    raise
                await emit(make_event("notice", code="ROLE_FALLBACK", message=exc.message))
                spec = self.default
            else:
                try:
                    yield backend
                finally:
                    await backend.aclose()
                return

        model = spec.model or self.gate.current_model
        self._mlx_seen.add(model)
        if len(self._mlx_seen) > 1 and not self._serial_noticed:
            self._serial_noticed = True
            await emit(make_event("notice", code="MLX_SERIALIZED",
                                  message="roles that need different local models run one at a time"))
        previous = self.gate.current_model
        async with self.gate.hold(model) as swapped:
            if swapped:
                await emit(make_event("notice", code="MODEL_SWAP",
                                      message=(f"switched the local model from {previous!r} to {model!r}; "
                                               "roles that need different local models run one at a time")))
            backend = self.backend_factory(spec) if self.backend_factory is not None \
                else EngineBackend(self.engine, self.top_p)
            try:
                yield backend
            finally:
                await backend.aclose()

    def describe(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for role in ROLE_ORDER:
            spec, _ = self.resolve(role)
            if spec.backend == "mlx":
                out[role.value] = f"mlx:{spec.model or 'loaded'}"
            else:
                out[role.value] = f"openai:{spec.model or self.openai_model or 'loaded'}"
        return out

    def count_tokens(self, text: str) -> int:
        counter = getattr(self.engine, "count_tokens", None)
        if callable(counter):
            return counter(text)
        return estimate_tokens(text)

    async def restore(self) -> None:
        if self.gate.swaps:
            await self.gate.restore(self._home)
