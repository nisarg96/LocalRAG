"""Web lookup flow for one chat message: decide, ask permission, search, audit.

The flow is stateless per request, so it works with a single SSE response:

1. POST /api/chat. `plan()` decides whether the message needs the web (see intent.py) and whether it is
   allowed. If permission is needed and not granted, the route answers with one SSE event
   `web_permission {query, reason}` and saves nothing.
2. The UI shows the exact query and re-sends the same message with options.web_decision =
   once | session | always | deny. The server recomputes the query from the message; it never uses a query
   sent by the client.

Decision table, checked in this order:
- policy "never"                          -> no web, even when the user forces it
- options.web == false                    -> no web
- weather question without a place        -> ask which city in the chat (no model call, nothing sent)
- options.web == true                     -> web wanted (the document-reference check is skipped:
                                             the user asked for it explicitly)
- otherwise intent.detect()               -> web wanted or not
- options.web_decision == "deny"          -> no web for this message
- policy "always"                         -> allowed (decision "always")
- session grant (until server restart)    -> allowed (decision "session")
- options.web_decision once/session/always -> allowed; session sets the in-memory grant, always sets
                                             policy "always" (revocable)
- otherwise                               -> ask
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from localrag.web import intent as web_intent
from localrag.web import store
from localrag.web.search import ClientFactory, SearchOutcome, WebResult, clean_query, search

DECISIONS = ("once", "session", "always", "deny")
CLARIFY_FINISH = "ask_location"
CLARIFY_TEXT = ("Which city do you want the weather for? Reply with just the city name. "
                "Your location is not detected or stored, and nothing has been sent to the web.")


@dataclass
class WebPlan:
    action: str                 # none | ask | clarify | search
    status: str = "not_needed"  # for none: not_needed | off | disabled | denied
    query: str = ""
    reason: str = ""
    decision: str = ""          # for search: once | session | always
    time_hint: str = ""         # for clarify: kept for the follow-up query

    def meta(self) -> dict[str, Any] | None:
        """What the UI is told about web use for this answer (no query unless one is sent)."""
        if self.action == "none" and self.status == "not_needed":
            return None
        return {"status": self.status}


@dataclass(frozen=True)
class WebHit:
    """A search result in the shape the prompt builder expects (label, text)."""
    result: WebResult

    @property
    def label(self) -> str:
        return f"web: {self.result.title} ({self.result.url})"

    @property
    def text(self) -> str:
        return self.result.snippet or self.result.title

    def source_dict(self, n: int) -> dict[str, Any]:
        return {"n": n, "kind": "web", "chunk_id": None, "doc_id": None, "path": self.result.url,
                "url": self.result.url, "title": self.result.title, "label": self.label,
                "snippet": self.result.snippet[:240], "score": None}


def _pending_clarification(conn: sqlite3.Connection, chat_id: str | None) -> dict[str, Any] | None:
    """gen_json of the chat's last assistant message when it asked for a city, else None."""
    if not chat_id:
        return None
    row = conn.execute("SELECT status, gen_json FROM messages WHERE chat_id = ? AND role = 'assistant' "
                       "ORDER BY seq DESC LIMIT 1", (chat_id,)).fetchone()
    if row is None or row["status"] != "complete" or not row["gen_json"]:
        return None
    try:
        gen = json.loads(row["gen_json"])
    except ValueError:
        return None
    return gen if gen.get("finish_reason") == CLARIFY_FINISH else None


def weather_query(place: str, time_hint: str = "") -> str:
    """Weather questions send a fixed template, not the user's sentence."""
    return clean_query(f"{place} weather {time_hint}")


def _wanted(conn: sqlite3.Connection, chat_id: str | None, message: str,
            force: bool | None) -> tuple[web_intent.Intent | None, str]:
    """(intent, reason shown in the dialog), or (None, '') when the message does not go to the web."""
    pending = _pending_clarification(conn, chat_id)
    place = web_intent.as_place_reply(message) if pending else None
    if place:
        return (web_intent.Intent(reason="weather", weather=True, place=place,
                                  time_hint=str(pending.get("time_hint") or "")),
                "you named the city for the weather question")
    if force:
        return (web_intent.weather_intent(message) or web_intent.Intent(reason="requested"),
                "you turned on Search the web for this message")
    found = web_intent.detect(message)
    if found is None:
        return None, ""
    return found, f'the question mentions "{found.reason}", which may need live information'


def plan(conn: sqlite3.Connection, app_state: Any, chat_id: str | None, message: str,
         force: bool | None, decision: str | None) -> WebPlan:
    """Decide what happens with the web for this message. May record a session or always grant."""
    policy = store.get_policy(conn)
    if policy == "never":
        wanted = force or web_intent.detect(message) is not None
        return WebPlan("none", status="disabled" if wanted else "not_needed")
    if force is False:
        return WebPlan("none", status="off")
    found, reason = _wanted(conn, chat_id, message, force)
    if found is None:
        return WebPlan("none")
    if found.weather and not found.place:
        return WebPlan("clarify", status="ask_location", time_hint=found.time_hint)
    query = weather_query(found.place, found.time_hint) if found.weather else clean_query(message)
    if not query:
        return WebPlan("none")
    if decision == "deny":
        return WebPlan("none", status="denied")
    if policy == "always":
        return WebPlan("search", status="allowed", query=query, decision="always")
    if getattr(app_state, "web_session_granted", False):
        return WebPlan("search", status="allowed", query=query, decision="session")
    if decision == "session":
        app_state.web_session_granted = True
    elif decision == "always":
        store.set_policy(conn, "always")
    if decision in ("once", "session", "always"):
        return WebPlan("search", status="allowed", query=query, decision=decision)
    return WebPlan("ask", status="ask", query=query, reason=reason)


async def run_search(conn: sqlite3.Connection, chat_id: str | None, web: WebPlan,
                     client_factory: ClientFactory | None = None) -> SearchOutcome:
    """Send the search and record it in the audit log (before sending, then with the outcome)."""
    request_id = store.audit_start(conn, chat_id, web.query, web.decision)
    outcome = await search(web.query, client_factory)
    store.audit_finish(conn, request_id, outcome.status, len(outcome.results))
    return outcome


def failure_text(query: str, outcome: SearchOutcome) -> str:
    if outcome.status == "no_results":
        return (f'The web search for "{query}" returned no results, so I have no web information to answer '
                "with. No web content was used in this reply.")
    return (f'The web search for "{query}" failed ({outcome.error or outcome.status}), so I have no web '
            "information to answer with. No web content was used in this reply.")
