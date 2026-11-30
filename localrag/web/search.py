"""DuckDuckGo HTML search. The only outbound request the app makes for web lookup.

Only the query text is sent, as the `q` parameter of a GET request. No cookies, no referrer, no region or
location parameter, no document content and no chat history. Results are the titles, links and snippets on
the result page; the result pages themselves are never fetched.

This scrapes an HTML page, not an API. If DuckDuckGo changes its markup or rate-limits the client, parsing
finds no results and the caller reports that instead of answering from the web.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

log = logging.getLogger("localrag")

SEARCH_URL = "https://html.duckduckgo.com/html/"
TIMEOUT_S = 8.0
MAX_RESULTS = 5
MAX_QUERY_CHARS = 200
MAX_TITLE_CHARS = 200
MAX_SNIPPET_CHARS = 500
# A generic browser-like agent: the HTML endpoint refuses some non-browser agents. Nothing user-specific.
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko)",
    "Accept": "text/html",
}

ClientFactory = Callable[[], httpx.AsyncClient]


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    snippet: str


@dataclass
class SearchOutcome:
    status: str                      # ok | no_results | error | timeout
    results: list[WebResult] = field(default_factory=list)
    error: str | None = None


def clean_query(text: str) -> str:
    """Collapse whitespace and cap at MAX_QUERY_CHARS, cutting at a word boundary when possible."""
    q = re.sub(r"\s+", " ", text).strip()
    if len(q) <= MAX_QUERY_CHARS:
        return q
    cut = q[:MAX_QUERY_CHARS]
    space = cut.rfind(" ")
    return (cut[:space] if space >= MAX_QUERY_CHARS // 2 else cut).strip()


def _default_client() -> httpx.AsyncClient:
    # No redirects: the query goes to SEARCH_URL and nowhere else.
    return httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=False)


def resolve_link(href: str) -> str | None:
    """The target of a result link. DuckDuckGo wraps targets in //duckduckgo.com/l/?uddg=<url>.
    Only absolute http(s) URLs are accepted."""
    if not href:
        return None
    url = urljoin("https://duckduckgo.com/", href.strip())
    parsed = urlparse(url)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [None])[0]
        if not target:
            return None
        url = target
        parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if parsed.netloc.endswith("duckduckgo.com"):
        return None  # internal links (ads, settings), not results
    return url


def _text(node) -> str:
    return re.sub(r"\s+", " ", node.get_text()).strip() if node else ""


def parse_results(html: str, limit: int = MAX_RESULTS) -> list[WebResult]:
    soup = BeautifulSoup(html, "html.parser")
    out: list[WebResult] = []
    seen: set[str] = set()
    for res in soup.select("div.result"):
        classes = res.get("class") or []
        if "result--ad" in classes or "result--no-result" in classes:
            continue
        link = res.select_one("a.result__a")
        if link is None:
            continue
        url = resolve_link(link.get("href", ""))
        if not url or url in seen:
            continue
        title = _text(link)[:MAX_TITLE_CHARS]
        snippet = _text(res.select_one(".result__snippet"))[:MAX_SNIPPET_CHARS]
        if not title and not snippet:
            continue
        seen.add(url)
        out.append(WebResult(title=title or url, url=url, snippet=snippet))
        if len(out) >= limit:
            break
    return out


async def search(query: str, client_factory: ClientFactory | None = None) -> SearchOutcome:
    """One GET to the DuckDuckGo HTML endpoint with only `q=<query>`. Never raises."""
    query = clean_query(query)
    try:
        async with (client_factory or _default_client)() as client:
            resp = await client.get(SEARCH_URL, params={"q": query}, headers=REQUEST_HEADERS, timeout=TIMEOUT_S)
        if resp.status_code != 200:
            # 202 with a challenge page is DuckDuckGo's rate limit.
            return SearchOutcome(status="error", error=f"search returned HTTP {resp.status_code}")
        results = parse_results(resp.text)
    except httpx.TimeoutException:
        return SearchOutcome(status="timeout", error="search timed out")
    except Exception as exc:  # noqa: BLE001 - reported to the user and the audit log, never raised
        log.warning("web search failed: %s", type(exc).__name__)
        return SearchOutcome(status="error", error=f"search failed ({type(exc).__name__})")
    return SearchOutcome(status="ok" if results else "no_results", results=results)
