import httpx
import pytest

from localrag.agent.backend import BackendError, EngineBackend, OpenAICompatBackend
from localrag.llm.engine import FakeEngine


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
