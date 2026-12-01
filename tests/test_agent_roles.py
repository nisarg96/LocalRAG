import asyncio

import pytest

from localrag.agent.backend import BackendError, EngineBackend
from localrag.agent.contracts import AgentError, Role, RoleSpec
from localrag.agent.roles import MlxGate, RoleRouter
from localrag.llm.engine import FakeEngine


def _collector():
    events: list[dict] = []

    async def emit(event: dict) -> None:
        events.append(event)

    return events, emit


def _codes(events: list[dict]) -> list[str]:
    return [e["code"] for e in events if e["type"] == "notice"]


def _router(engine, specs, *, default=None, allow_swap=False, cached=True, busy=lambda: False,
            on_swap=None, on_restore=None, backend_factory=None):
    gate = MlxGate(engine, busy=busy, on_swap=on_swap, on_restore=on_restore)
    return RoleRouter(
        specs, engine=engine, gate=gate,
        default=default or RoleSpec(Role.PLANNER, "mlx"),
        allow_mlx_swap=allow_swap,
        is_cached=lambda _model: cached,
        backend_factory=backend_factory,
    )


def test_default_role_specs_use_loaded_model():
    router = _router(FakeEngine(model_id="A"), {})
    assert router.describe() == {
        "planner": "mlx:loaded", "explorer": "mlx:loaded", "editor": "mlx:loaded", "reviewer": "mlx:loaded",
    }


async def test_role_fallback_when_swap_disabled_emits_notice():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.EDITOR: RoleSpec(Role.EDITOR, "mlx", "other/m")}, allow_swap=False, cached=False)
    events, emit = _collector()
    async with router.use(Role.EDITOR, emit) as backend:
        assert isinstance(backend, EngineBackend)
    assert "ROLE_FALLBACK" in _codes(events)
    assert engine.model_id == "A"


async def test_swap_serialised_and_restored():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.PLANNER: RoleSpec(Role.PLANNER, "mlx", "A"),
                              Role.EDITOR: RoleSpec(Role.EDITOR, "mlx", "B")}, allow_swap=True)
    events, emit = _collector()
    active = 0
    max_active = 0

    async def run(role: Role) -> None:
        nonlocal active, max_active
        async with router.use(role, emit):
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1

    await asyncio.gather(run(Role.PLANNER), run(Role.EDITOR))
    assert max_active == 1
    assert router.gate.swaps >= 1
    codes = _codes(events)
    assert "MODEL_SWAP" in codes and "MLX_SERIALIZED" in codes
    await router.restore()
    assert engine.model_id == "A"


async def test_same_model_holders_share_gate():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.EXPLORER: RoleSpec(Role.EXPLORER, "mlx", "A"),
                              Role.REVIEWER: RoleSpec(Role.REVIEWER, "mlx", "A")})
    _, emit = _collector()
    active = 0
    max_active = 0

    async def run(role: Role) -> None:
        nonlocal active, max_active
        async with router.use(role, emit):
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1

    await asyncio.gather(run(Role.EXPLORER), run(Role.REVIEWER))
    assert max_active == 2
    assert router.gate.swaps == 0


async def test_swap_refused_when_chat_busy():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.EDITOR: RoleSpec(Role.EDITOR, "mlx", "B")}, allow_swap=True, busy=lambda: True)
    _, emit = _collector()
    with pytest.raises(AgentError) as exc:
        async with router.use(Role.EDITOR, emit):
            pass
    assert exc.value.code == "MODEL_BORROWED"
    assert engine.model_id == "A"


async def test_empty_model_never_swaps_and_callbacks_only_on_real_swap():
    engine = FakeEngine(model_id="A")
    swapped_to: list[str] = []
    restored: list[int] = []
    router = _router(engine, {Role.PLANNER: RoleSpec(Role.PLANNER, "mlx", ""),
                              Role.EDITOR: RoleSpec(Role.EDITOR, "mlx", "B")},
                     allow_swap=True,
                     on_swap=lambda m: swapped_to.append(m), on_restore=lambda: restored.append(1))
    _, emit = _collector()
    async with router.use(Role.PLANNER, emit):
        pass
    assert router.gate.swaps == 0
    assert swapped_to == []

    async with router.use(Role.EDITOR, emit):
        pass
    assert swapped_to == ["B"]

    await router.restore()
    assert restored == [1]
    assert engine.model_id == "A"


async def test_uncached_model_falls_back():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.EDITOR: RoleSpec(Role.EDITOR, "mlx", "B")}, allow_swap=True, cached=False)
    spec, notice = router.resolve(Role.EDITOR)
    assert spec is router.default
    assert notice is not None
    events, emit = _collector()
    async with router.use(Role.EDITOR, emit):
        pass
    assert "ROLE_FALLBACK" in _codes(events)
    assert engine.model_id == "A"


async def test_openai_role_non_local_falls_back_to_default():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.EXPLORER: RoleSpec(Role.EXPLORER, "openai", "qwen",
                                                       base_url="https://api.example.com/v1")})
    events, emit = _collector()
    async with router.use(Role.EXPLORER, emit) as backend:
        assert isinstance(backend, EngineBackend)
    assert "ROLE_FALLBACK" in _codes(events)


async def test_openai_role_non_local_without_fallback_raises():
    engine = FakeEngine(model_id="A")
    router = _router(engine, {Role.EXPLORER: RoleSpec(Role.EXPLORER, "openai", "qwen",
                                                       base_url="https://api.example.com/v1", fallback="none")})
    _, emit = _collector()
    with pytest.raises(BackendError) as exc:
        async with router.use(Role.EXPLORER, emit):
            pass
    assert exc.value.code == "BACKEND_NOT_LOCAL"


def test_describe_lists_all_roles():
    router = _router(FakeEngine(model_id="A"), {Role.EXPLORER: RoleSpec(Role.EXPLORER, "openai", "qwen",
                                                                       base_url="http://127.0.0.1:11434/v1")})
    described = router.describe()
    assert set(described) == {"planner", "explorer", "editor", "reviewer"}
    assert described["explorer"] == "openai:qwen"
    assert described["planner"] == "mlx:loaded"


async def test_backend_factory_seam_used():
    closed: list[int] = []

    class Sentinel:
        async def aclose(self) -> None:
            closed.append(1)

    sentinel = Sentinel()
    router = _router(FakeEngine(model_id="A"), {}, backend_factory=lambda spec: sentinel)
    _, emit = _collector()
    async with router.use(Role.PLANNER, emit) as backend:
        assert backend is sentinel
    assert closed == [1]
