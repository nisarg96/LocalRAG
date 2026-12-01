import asyncio

import pytest

from localrag.agent import loop
from localrag.agent.backend import BackendError
from localrag.agent.sandbox import Workspace


class Scripted:
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    async def complete(self, messages, *, max_tokens, temperature):
        self.seen.append([dict(m) for m in messages])
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self):
        return None


@pytest.fixture()
def ws(tmp_path):
    (tmp_path / "app.py").write_text("print('hello')\n")
    return Workspace(tmp_path)


async def collect(gen):
    return [e async for e in gen]


def types(events):
    return [e["type"] for e in events]


async def test_read_then_final(ws):
    backend = Scripted(['{"tool": "read_file", "args": {"path": "app.py"}}', '{"final": "Plan: none"}'])
    events = await collect(loop.run("explain app.py", backend, ws))
    assert types(events) == ["step", "tool_call", "tool_result", "step", "final"]
    assert events[2]["ok"] is True
    assert events[-1]["text"] == "Plan: none"
    # The model saw the tool result on the second call.
    assert any("print('hello')" in m["content"] for m in backend.seen[1])


async def test_tool_error_goes_back_to_model(ws):
    backend = Scripted(['{"tool": "read_file", "args": {"path": "../x"}}', '{"final": "ok"}'])
    events = await collect(loop.run("t", backend, ws))
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["ok"] is False
    assert "outside" in result["preview"]


async def test_malformed_reply_is_repaired_once(ws):
    backend = Scripted(["sure! here you go", '{"final": "done"}'])
    events = await collect(loop.run("t", backend, ws))
    assert types(events) == ["step", "repair", "step", "final"]
    assert "not valid" in backend.seen[1][-1]["content"]


async def test_repeated_malformed_replies_stop_the_run(ws):
    backend = Scripted(["no", "still no", "nope", '{"final": "never"}'])
    events = await collect(loop.run("t", backend, ws))
    assert events[-1] == {"type": "error", "code": "PROTOCOL_FAILED", "message": events[-1]["message"]}
    assert "final" not in types(events)


async def test_step_limit(ws):
    backend = Scripted(['{"tool": "list_dir", "args": {}}'] * 3)
    events = await collect(loop.run("t", backend, ws, max_steps=3))
    assert events[-1] == {"type": "stopped", "reason": "max_steps"}
    assert types(events).count("tool_call") == 3


async def test_backend_error_is_reported(ws):
    backend = Scripted([BackendError("BACKEND_UNREACHABLE", "down")])
    events = await collect(loop.run("t", backend, ws))
    assert events[-1] == {"type": "error", "code": "BACKEND_UNREACHABLE", "message": "down"}


async def test_cancel_before_start(ws):
    cancel = asyncio.Event()
    cancel.set()
    events = await collect(loop.run("t", Scripted([]), ws, cancel=cancel))
    assert events == [{"type": "stopped", "reason": "cancelled"}]


@pytest.mark.parametrize("mode", [loop.Mode.MANUAL, loop.Mode.AUTO])
async def test_unavailable_modes_refuse_before_calling_model(ws, mode):
    backend = Scripted([])
    events = await collect(loop.run("t", backend, ws, mode=mode))
    assert events[0]["code"] == "MODE_NOT_AVAILABLE"
    assert backend.seen == []


async def test_system_prompt_lists_only_read_tools(ws):
    backend = Scripted(['{"final": "x"}'])
    await collect(loop.run("t", backend, ws))
    system = backend.seen[0][0]["content"]
    assert "read_file" in system and "grep" in system and "list_dir" in system
    assert "Mode: plan" in system


async def test_context_budget_stops_the_run(ws, monkeypatch):
    monkeypatch.setattr(loop, "MAX_CONTEXT_CHARS", 5)
    backend = Scripted(['{"tool": "list_dir", "args": {}}', '{"final": "never"}'])
    events = await collect(loop.run("t", backend, ws))
    assert events[-1] == {"type": "stopped", "reason": "context_budget"}
    assert "final" not in types(events)


async def test_tool_runs_off_the_event_loop(ws, monkeypatch):
    import time
    monkeypatch.setattr(loop, "run_tool", lambda name, args, w: (time.sleep(0.3), "done")[1])
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    t = asyncio.create_task(ticker())
    backend = Scripted(['{"tool": "read_file", "args": {"path": "app.py"}}', '{"final": "x"}'])
    events = await collect(loop.run("t", backend, ws))
    t.cancel()
    assert types(events)[-1] == "final"
    assert ticks >= 10
