import httpx
import pytest

from localrag.agent.backend import BackendError, EngineBackend, OpenAICompatBackend, collect
from localrag.llm.engine import FakeEngine
from localrag.rag.chunker import estimate_tokens


def _transport(handler):
    return httpx.MockTransport(handler)


async def test_openai_backend_returns_content():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = request.read().decode()
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello there"}}]})

    b = OpenAICompatBackend("http://127.0.0.1:11434/v1", "qwen", transport=_transport(handler))
    out = await b.complete([{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.0)
    assert out == "hello there"
    assert seen["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert '"stream":false' in seen["body"].replace(" ", "")
    await b.aclose()


@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://10.0.0.5:8000/v1", "http://host.docker.internal/v1"])
def test_non_local_hosts_are_refused(url):
    with pytest.raises(BackendError) as exc:
        OpenAICompatBackend(url, "m")
    assert exc.value.code == "BACKEND_NOT_LOCAL"


def test_bad_url_and_missing_model_are_refused():
    with pytest.raises(BackendError):
        OpenAICompatBackend("ftp://127.0.0.1/v1", "m")
    with pytest.raises(BackendError):
        OpenAICompatBackend("http://127.0.0.1:11434/v1", "  ")


async def test_http_error_and_bad_body_are_backend_errors():
    b = OpenAICompatBackend("http://localhost:1234/v1", "m", transport=_transport(lambda r: httpx.Response(500)))
    with pytest.raises(BackendError) as exc:
        await b.complete([], max_tokens=1, temperature=0.0)
    assert exc.value.code == "BACKEND_ERROR"
    b2 = OpenAICompatBackend("http://localhost:1234/v1", "m",
                             transport=_transport(lambda r: httpx.Response(200, json={"nope": 1})))
    with pytest.raises(BackendError) as exc:
        await b2.complete([], max_tokens=1, temperature=0.0)
    assert exc.value.code == "BACKEND_BAD_RESPONSE"


async def test_unreachable_server_is_backend_error():
    def boom(request):
        raise httpx.ConnectError("refused", request=request)

    b = OpenAICompatBackend("http://127.0.0.1:9/v1", "m", transport=_transport(boom))
    with pytest.raises(BackendError) as exc:
        await b.complete([], max_tokens=1, temperature=0.0)
    assert exc.value.code == "BACKEND_UNREACHABLE"


async def test_engine_backend_collects_tokens():
    engine = FakeEngine(reply='{"final": "ok"}')
    b = EngineBackend(engine)
    out = await b.complete([{"role": "user", "content": "x"}], max_tokens=50, temperature=0.1)
    assert out.strip() == '{"final": "ok"}'


async def test_openai_stream_parses_sse_deltas():
    seen = {}
    sse = (b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
           b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
           b'data: [DONE]\n\n')

    def handler(request):
        seen["body"] = request.read().decode()
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    b = OpenAICompatBackend("http://127.0.0.1:11434/v1", "qwen", transport=_transport(handler))
    chunks = [c async for c in b.stream([{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.0)]
    assert chunks == ["he", "llo"]
    assert '"stream":true' in seen["body"].replace(" ", "")
    await b.aclose()


async def test_openai_stream_http_error_is_backend_error():
    b = OpenAICompatBackend("http://localhost:1234/v1", "m", transport=_transport(lambda r: httpx.Response(500)))
    with pytest.raises(BackendError) as exc:
        _ = [c async for c in b.stream([], max_tokens=1, temperature=0.0)]
    assert exc.value.code == "BACKEND_ERROR"
    await b.aclose()


async def test_engine_backend_stream_yields_tokens():
    engine = FakeEngine(reply="a b c")
    b = EngineBackend(engine)
    chunks = [c async for c in b.stream([{"role": "user", "content": "x"}], max_tokens=50, temperature=0.1)]
    assert "".join(chunks).split() == ["a", "b", "c"]
    assert len(chunks) > 1


async def test_collect_uses_stream_when_available_and_calls_on_delta():
    engine = FakeEngine(reply="a b c")
    b = EngineBackend(engine)
    deltas: list[str] = []

    async def on_delta(piece: str) -> None:
        deltas.append(piece)

    out = await collect(b, [{"role": "user", "content": "x"}], max_tokens=50, temperature=0.1, on_delta=on_delta)
    assert out.split() == ["a", "b", "c"]
    assert deltas and "".join(deltas) == out


async def test_collect_falls_back_to_complete():
    class CompleteOnly:
        async def complete(self, messages, *, max_tokens, temperature):
            return "whole reply"

    out = await collect(CompleteOnly(), [], max_tokens=5, temperature=0.0)
    assert out == "whole reply"


def test_count_tokens_fallback_estimate():
    engine = FakeEngine()
    assert not hasattr(engine, "count_tokens")
    b = EngineBackend(engine)
    assert b.count_tokens("hello world") == estimate_tokens("hello world")
