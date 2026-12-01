import asyncio
import threading
import time

from localrag.llm.engine import MlxEngine


def test_queued_generation_with_cancel_set_still_completes(monkeypatch):
    """A generation queued behind a long job and cancelled before it starts must still finish its stream."""
    eng = MlxEngine("unused-model")
    release = threading.Event()
    eng._submit(lambda: release.wait(5), asyncio.new_event_loop())  # blocks the worker thread

    def fake_sync(messages, max_tokens, temperature, top_p, cancel, emit):
        return {"finish_reason": "cancelled" if cancel.is_set() else "stop", "tokens_out": 0}

    monkeypatch.setattr(eng, "_generate_sync", fake_sync)

    async def run():
        cancel = threading.Event()
        cancel.set()
        q, done = await eng.generate([{"role": "user", "content": "hi"}],
                                     max_tokens=8, temperature=0.0, top_p=1.0, cancel=cancel)
        release.set()  # let the queued generation run
        seen = []
        while True:
            item = await asyncio.wait_for(q.get(), timeout=5)
            if item is None:
                break
            seen.append(item)
        result = await asyncio.wait_for(done, timeout=5)
        return seen, result

    seen, result = asyncio.run(run())
    assert seen == []
    assert result["finish_reason"] == "cancelled"
    eng.shutdown()


def test_failed_load_leaves_error_state_not_loading(monkeypatch):
    """A load that raises must not leave the engine reporting 'loading' (chat and retry would stay blocked)."""
    import pytest

    mlx_lm = pytest.importorskip("mlx_lm")

    def boom(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(mlx_lm, "load", boom)
    eng = MlxEngine("unused-model")
    try:
        with pytest.raises(RuntimeError):
            asyncio.run(eng.load())
        assert eng.state.state == "error"
        assert "out of memory" in (eng.state.error or "")
    finally:
        eng.shutdown()
