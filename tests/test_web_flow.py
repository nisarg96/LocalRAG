"""Web lookup through POST /api/chat: permission, policy, weather clarification, audit. No network: the app's
httpx client factory is replaced with a MockTransport that records every request."""
import json
from pathlib import Path

import httpx
import pytest

from localrag import db
from localrag.llm.prompts import WEB_NOTE
from localrag.web.flow import CLARIFY_TEXT
from tests.conftest import HEADERS
from tests.test_chat_api import _events, _wait_job

FIXTURES = Path(__file__).parent / "fixtures" / "web"
NEWS = "What is the latest news about the Mars mission?"


class Net:
    """Stands in for the network. `requests` holds every request the app tried to send."""

    def __init__(self, page: str = "ddg_results.html", error: Exception | None = None):
        self.requests: list[httpx.Request] = []
        self.clients = 0
        self.page, self.error = page, error

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error:
            raise self.error
        return httpx.Response(200, text=(FIXTURES / self.page).read_text(encoding="utf-8"))

    def factory(self) -> httpx.AsyncClient:
        self.clients += 1
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


@pytest.fixture()
def net(client):
    n = Net()
    client.app.state.web_client_factory = n.factory
    return n


def chat(client, message, chat_id=None, **options):
    with client.stream("POST", "/api/chat", json={"chat_id": chat_id, "message": message, "options": options},
                       headers=HEADERS) as resp:
        assert resp.status_code == 200, resp.read()
        return _events(resp)


def counts(settings):
    conn = db.connect(settings.db_path)
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("chats", "messages", "web_requests")}


def audit(settings):
    return [dict(r) for r in db.connect(settings.db_path).execute("SELECT * FROM web_requests ORDER BY id")]


def answer(events):
    return "".join(d["t"] for e, d in events if e == "token")


def test_first_request_asks_and_saves_nothing(client, net, settings):
    events = chat(client, NEWS)
    assert events == [("web_permission", {"query": NEWS, "reason": events[0][1]["reason"]})]
    assert "latest" in events[0][1]["reason"]
    assert counts(settings) == {"chats": 0, "messages": 0, "web_requests": 0}
    assert net.clients == 0 and net.requests == []
    assert client.app.state.engine.calls == []


def test_once_searches_cites_web_sources_and_audits(client, net, settings):
    asked = chat(client, NEWS)[0][1]
    events = chat(client, NEWS, web_decision="once")
    names = [e for e, _ in events]
    assert names[0] == "meta" and names[-1] == "done"
    meta = events[0][1]
    assert meta["web"] == {"status": "ok", "query": asked["query"], "result_count": 5}
    web_sources = [s for s in meta["sources"] if s.get("kind") == "web"]
    assert len(web_sources) == 5 and [s["n"] for s in web_sources] == [1, 2, 3, 4, 5]
    assert web_sources[0]["label"] == "web: Paris Weather Forecast (https://weather.example.com/paris?day=tomorrow)"

    # Exactly one request, carrying only the query the dialog showed.
    assert len(net.requests) == 1
    assert dict(net.requests[0].url.params) == {"q": asked["query"]}

    prompt = json.loads(db.connect(settings.db_path).execute(
        "SELECT prompt_json FROM messages WHERE id=?", (meta["assistant_message_id"],)).fetchone()[0])
    assert {"role": "system", "content": WEB_NOTE} in prompt
    assert "[1] (web: Paris Weather Forecast (https://weather.example.com/paris?day=tomorrow))" in prompt[-1]["content"]
    assert "Tomorrow: light rain" in prompt[-1]["content"]

    rows = audit(settings)
    assert len(rows) == 1
    assert rows[0]["query"] == asked["query"] and rows[0]["decision"] == "once"
    assert rows[0]["status"] == "ok" and rows[0]["result_count"] == 5 and rows[0]["chat_id"] == meta["chat_id"]

    # "once" covers that message only: the next live question asks again.
    again = chat(client, "Who won the match?", chat_id=meta["chat_id"])
    assert [e for e, _ in again] == ["web_permission"]
    assert len(net.requests) == 1


def test_session_grant_lasts_until_revoked(client, net, settings):
    chat(client, NEWS, web_decision="session")
    assert client.get("/api/web/settings", headers=HEADERS).json() == {"policy": "ask", "session_granted": True}
    events = chat(client, "What is the price of gold today?")
    assert events[0][0] == "meta" and events[0][1]["web"]["status"] == "ok"
    assert [r["decision"] for r in audit(settings)] == ["session", "session"]
    assert len(net.requests) == 2

    r = client.delete("/api/web/permission", headers=HEADERS)
    assert r.json() == {"policy": "ask", "session_granted": False}
    assert [e for e, _ in chat(client, "What is the price of gold today?")] == ["web_permission"]
    assert len(net.requests) == 2


def test_session_grant_is_in_memory_only(settings, net):
    from fastapi.testclient import TestClient

    from localrag.api.app import create_app
    from localrag.llm.engine import FakeEngine
    from localrag.rag.embedder import HashEmbedder
    from tests.conftest import TOKEN

    def make():
        app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
        app.state.web_client_factory = net.factory
        return TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}")

    with make() as c:
        chat(c, NEWS, web_decision="session")
    with make() as c:  # a server restart forgets the session grant
        assert [e for e, _ in chat(c, NEWS)] == ["web_permission"]


def test_always_is_stored_and_revocable(client, net, settings):
    chat(client, NEWS, web_decision="always")
    assert client.get("/api/web/settings", headers=HEADERS).json()["policy"] == "always"
    conn = db.connect(settings.db_path)
    assert conn.execute("SELECT value FROM app_settings WHERE key='web_policy'").fetchone()[0] == "always"
    events = chat(client, "Who won the match?")
    assert events[0][0] == "meta"
    assert [r["decision"] for r in audit(settings)] == ["always", "always"]

    assert client.delete("/api/web/permission", headers=HEADERS).json()["policy"] == "ask"
    assert [e for e, _ in chat(client, "Who won the match?")] == ["web_permission"]
    assert len(net.requests) == 2


def test_deny_answers_without_web(client, net, settings):
    events = chat(client, NEWS, web_decision="deny")
    assert events[0][0] == "meta" and events[-1][0] == "done"
    assert events[0][1]["web"] == {"status": "denied"}
    assert not any(s.get("kind") == "web" for s in events[0][1]["sources"])
    assert net.clients == 0 and net.requests == []
    assert audit(settings) == []
    assert counts(settings)["messages"] == 2
    assert len(client.app.state.engine.calls) == 1


@pytest.mark.parametrize("options", [{}, {"web": True}, {"web": True, "web_decision": "once"},
                                     {"web_decision": "always"}])
def test_policy_never_blocks_all_web_calls(client, net, settings, options):
    r = client.put("/api/web/settings", json={"policy": "never"}, headers=HEADERS)
    assert r.status_code == 200 and r.json()["policy"] == "never"
    events = chat(client, NEWS, **options)
    assert events[0][0] == "meta" and events[0][1]["web"] == {"status": "disabled"}
    assert net.clients == 0 and net.requests == []
    assert audit(settings) == []
    assert client.get("/api/web/settings", headers=HEADERS).json()["policy"] == "never"


def test_policy_never_skips_weather_clarification(client, net):
    client.put("/api/web/settings", json={"policy": "never"}, headers=HEADERS)
    events = chat(client, "Will it rain tomorrow?")
    assert answer(events) != CLARIFY_TEXT
    assert len(client.app.state.engine.calls) == 1 and net.requests == []


def test_policy_always_searches_without_asking(client, net, settings):
    client.put("/api/web/settings", json={"policy": "always"}, headers=HEADERS)
    events = chat(client, NEWS)
    assert events[0][0] == "meta" and len(net.requests) == 1
    assert audit(settings)[0]["decision"] == "always"


def test_toggle_off_and_force(client, net, settings):
    events = chat(client, NEWS, web=False)
    assert events[0][0] == "meta" and events[0][1]["web"] == {"status": "off"}
    assert net.requests == []

    # Forcing a question that has no live wording still asks first, with the message as the query.
    events = chat(client, "What is our refund policy?", web=True)
    assert events == [("web_permission", {"query": "What is our refund policy?",
                                          "reason": "you turned on Search the web for this message"})]
    assert net.requests == []


def test_settings_validation_and_token(client):
    assert client.get("/api/web/settings", headers=HEADERS).json() == {"policy": "ask", "session_granted": False}
    assert client.put("/api/web/settings", json={"policy": "sometimes"}, headers=HEADERS).status_code == 422
    for method, path in (("GET", "/api/web/settings"), ("PUT", "/api/web/settings"),
                         ("DELETE", "/api/web/permission"), ("GET", "/api/web/log")):
        assert client.request(method, path, json={"policy": "ask"}).status_code == 403
    r = client.post("/api/chat", json={"message": NEWS, "options": {"web_decision": "maybe"}}, headers=HEADERS)
    assert r.status_code == 422


def test_query_cap_and_no_document_content_sent(client, net, settings, docs_dir):
    secret = "Project Bluebird budget is 4.2 million"
    (docs_dir / "plan.md").write_text(f"{secret}. The latest launch slipped to May.", encoding="utf-8")
    r = client.post("/api/sources", json={"path": str(docs_dir)}, headers=HEADERS)
    assert _wait_job(client, r.json()["job_id"])["status"] == "succeeded"

    first = chat(client, "Hi there, a question for you.")  # earlier turn in the same chat
    chat_id = first[0][1]["chat_id"]
    long = "What is the latest launch news " + " ".join(f"detail{i}" for i in range(120))
    asked = chat(client, long, chat_id=chat_id)[0][1]
    assert len(asked["query"]) <= 200 and long.startswith(asked["query"])

    events = chat(client, long, chat_id=chat_id, web_decision="once")
    meta = events[0][1]
    assert any(s.get("kind") != "web" for s in meta["sources"])  # local sources were used for the answer
    assert len(net.requests) == 1
    req = net.requests[0]
    assert req.method == "GET" and req.url.host == "html.duckduckgo.com"
    assert dict(req.url.params) == {"q": asked["query"]}
    assert req.content == b""
    sent = str(req.url) + json.dumps(dict(req.headers))
    for leaked in ("Bluebird", "4.2 million", "Hi there", "slipped"):
        assert leaked not in sent
    assert audit(settings)[0]["query"] == asked["query"]


def test_weather_without_place_asks_for_city(client, net, settings):
    events = chat(client, "Will it rain tomorrow?")
    assert [e for e, _ in events] == ["meta", "token", "done"]
    assert answer(events) == CLARIFY_TEXT
    assert client.app.state.engine.calls == []   # no model call
    assert net.clients == 0 and net.requests == []  # no network call
    assert audit(settings) == []
    chat_id = events[0][1]["chat_id"]
    msgs = client.get(f"/api/chats/{chat_id}", headers=HEADERS).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"] == CLARIFY_TEXT

    # The next message names the city. The query is a fixed template, not the earlier sentence.
    asked = chat(client, "Lyon", chat_id=chat_id)
    assert asked[0] == ("web_permission", {"query": "Lyon weather tomorrow",
                                            "reason": "you named the city for the weather question"})
    assert counts(settings)["messages"] == 2
    events = chat(client, "Lyon", chat_id=chat_id, web_decision="once")
    assert events[0][1]["web"]["query"] == "Lyon weather tomorrow"
    assert dict(net.requests[0].url.params) == {"q": "Lyon weather tomorrow"}
    assert len(client.app.state.engine.calls) == 1


def test_fixed_replies_are_not_rateable(client, net):
    """The city question is not a model answer, so it cannot become feedback or training data."""
    events = chat(client, "Will it rain tomorrow?")
    assert events[-1] == ("done", {"finish_reason": "ask_location", "tokens_out": 0, "latency_ms": 0})
    r = client.put(f"/api/messages/{events[0][1]['assistant_message_id']}/feedback", json={"rating": 1},
                   headers=HEADERS)
    assert r.status_code == 400


def test_weather_with_place_goes_to_permission(client, net):
    events = chat(client, "What's the weather in Paris tomorrow?")
    assert events[0] == ("web_permission", {"query": "Paris weather tomorrow", "reason": events[0][1]["reason"]})


def test_city_reply_only_counts_right_after_the_question(client, net):
    chat_id = chat(client, "Will it rain tomorrow?")[0][1]["chat_id"]
    chat(client, "Never mind, what is our refund policy?", chat_id=chat_id)
    events = chat(client, "Lyon", chat_id=chat_id)
    assert events[0][0] == "meta" and events[0][1].get("web") is None


@pytest.mark.parametrize("net_kwargs, status, words", [
    ({"page": "ddg_empty.html"}, "no_results", "returned no results"),
    ({"error": httpx.ConnectTimeout("slow")}, "timeout", "failed"),
    ({"error": httpx.ConnectError("offline")}, "error", "failed"),
])
def test_search_failure_is_reported_not_invented(client, settings, net_kwargs, status, words):
    n = Net(**net_kwargs)
    client.app.state.web_client_factory = n.factory
    events = chat(client, NEWS, web_decision="once")
    text = answer(events)
    assert words in text and NEWS in text and "No web content was used" in text
    assert events[0][1]["web"] == {"status": status, "query": NEWS, "result_count": 0}
    assert client.app.state.engine.calls == []  # the model is not asked to answer a live question blind
    assert [(r["status"], r["result_count"], r["decision"]) for r in audit(settings)] == [(status, 0, "once")]


def test_web_log_lists_newest_first_and_caps(client, net, settings):
    conn = db.connect(settings.db_path)
    for i in range(105):
        conn.execute("INSERT INTO web_requests(created_at, chat_id, query, decision, result_count, status) "
                     "VALUES ('t', NULL, ?, 'once', 0, 'ok')", (f"q{i}",))
    log = client.get("/api/web/log", headers=HEADERS).json()
    assert len(log) == 100 and log[0]["query"] == "q104"
    assert set(log[0]) == {"id", "created_at", "chat_id", "query", "decision", "result_count", "status"}


def test_audit_survives_chat_deletion(client, net, settings):
    chat_id = chat(client, NEWS, web_decision="once")[0][1]["chat_id"]
    assert client.delete(f"/api/chats/{chat_id}", headers=HEADERS).status_code == 204
    assert len(audit(settings)) == 1


def test_existing_guards_come_first(client, net, settings, monkeypatch):
    from localrag.train.manager import TrainManager

    with monkeypatch.context() as m:  # scoped: undoing the outer monkeypatch would drop the temp data dir
        m.setattr(TrainManager, "running", property(lambda self: True))
        r = client.post("/api/chat", json={"message": NEWS, "options": {"web_decision": "once"}}, headers=HEADERS)
        assert r.status_code == 423
    client.app.state.engine.state.state = "loading"
    r = client.post("/api/chat", json={"message": NEWS, "options": {"web_decision": "once"}}, headers=HEADERS)
    assert r.status_code == 503
    assert net.requests == [] and audit(settings) == []


def test_changing_policy_ends_session_grant(client, net):
    chat(client, NEWS, web_decision="session")
    assert client.put("/api/web/settings", json={"policy": "ask"}, headers=HEADERS).json() == {
        "policy": "ask", "session_granted": False}
    assert [e for e, _ in chat(client, NEWS)] == ["web_permission"]
    assert len(net.requests) == 1


def test_audit_row_is_written_before_the_request(client, settings):
    seen_during_request = []

    class Recording(Net):
        def handler(self, request):
            seen_during_request.extend(audit(settings))
            return super().handler(request)

    n = Recording()
    client.app.state.web_client_factory = n.factory
    chat(client, NEWS, web_decision="once")
    assert [(r["query"], r["status"]) for r in seen_during_request] == [(NEWS, "pending")]
    assert [(r["query"], r["status"]) for r in audit(settings)] == [(NEWS, "ok")]
