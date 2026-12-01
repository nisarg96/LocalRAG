import asyncio
from pathlib import Path

import httpx

from localrag.web import search as web_search

FIXTURES = Path(__file__).parent / "fixtures" / "web"


def _html(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _client_factory(handler, calls: list):
    def factory():
        calls.append(1)
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return factory


def test_parser_handles_redirects_ads_non_http_duplicates_and_limit():
    results = web_search.parse_results(_html("ddg_results.html"))
    urls = [r.url for r in results]
    assert urls == [
        "https://weather.example.com/paris?day=tomorrow",   # uddg redirect decoded
        "http://meteo.example.org/fr/paris",                # direct http link kept
        "https://three.example.net/a",
        "https://four.example.net/b",
        "https://five.example.net/c",
    ]  # ad, javascript:, ftp:// and the duplicate skipped; capped at 5
    assert results[0].title == "Paris Weather Forecast"
    assert results[0].snippet == "Tomorrow: light rain, high 14°C, low 9°C."
    assert all(u.startswith(("http://", "https://")) for u in urls)


def test_parser_empty_page():
    assert web_search.parse_results(_html("ddg_empty.html")) == []
    assert web_search.parse_results("<html><body>unexpected markup</body></html>") == []


def test_resolve_link():
    assert web_search.resolve_link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fx&rut=1") == "https://a.example/x"
    assert web_search.resolve_link("javascript:alert(1)") is None
    assert web_search.resolve_link("//duckduckgo.com/l/?uddg=file%3A%2F%2F%2Fetc%2Fpasswd") is None
    assert web_search.resolve_link("//duckduckgo.com/l/?rut=1") is None
    assert web_search.resolve_link("/settings") is None
    assert web_search.resolve_link("mailto:a@example.com") is None


def test_query_is_capped_at_200_chars():
    long = "latest " + " ".join(f"word{i}" for i in range(200))
    q = web_search.clean_query(long)
    assert len(q) <= 200 and long.startswith(q)
    assert web_search.clean_query("  a \n\t b  ") == "a b"
    assert len(web_search.clean_query("x" * 500)) == 200


def test_only_the_query_is_sent():
    seen: list[httpx.Request] = []
    calls: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=_html("ddg_results.html"))

    out = asyncio.run(web_search.search("x" * 300, _client_factory(handler, calls)))
    assert out.status == "ok" and len(out.results) == 5
    assert len(seen) == 1
    req = seen[0]
    assert req.method == "GET"
    assert req.url.scheme == "https" and req.url.host == "html.duckduckgo.com" and req.url.path == "/html/"
    assert dict(req.url.params) == {"q": "x" * 200}
    assert req.content == b""
    assert "cookie" not in req.headers and "referer" not in req.headers


def test_failures_never_raise():
    def timeout(request):
        raise httpx.ConnectTimeout("slow")

    def blocked(request):
        return httpx.Response(202, text="<html>anomaly</html>")

    def empty(request):
        return httpx.Response(200, text=_html("ddg_empty.html"))

    assert asyncio.run(web_search.search("q", _client_factory(timeout, []))).status == "timeout"
    out = asyncio.run(web_search.search("q", _client_factory(blocked, [])))
    assert out.status == "error" and "202" in out.error and out.results == []
    out = asyncio.run(web_search.search("q", _client_factory(empty, [])))
    assert out.status == "no_results" and out.results == []


def test_search_query_is_not_logged(caplog):
    import logging

    from localrag.__main__ import _quiet_http_loggers

    prev = {n: logging.getLogger(n).level for n in ("httpx", "httpcore")}
    try:
        _quiet_http_loggers()
        caplog.set_level(logging.INFO)
        asyncio.run(web_search.search("private salary question",
                                      _client_factory(lambda req: httpx.Response(200, text="<html></html>"), [])))
        assert "salary" not in caplog.text
    finally:
        for n, level in prev.items():
            logging.getLogger(n).setLevel(level)
