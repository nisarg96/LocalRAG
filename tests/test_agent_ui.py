"""Static checks for the agent panel: markup, JS contract with the REST/SSE schema, CSS tokens. Python only."""

from __future__ import annotations

import re
from pathlib import Path

from localrag.agent.contracts import EVENT_FIELDS

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
AGENT_JS = WEB / "js" / "agent.js"
AGENT_VIEW_JS = WEB / "js" / "agent_view.js"
API_JS = WEB / "js" / "api.js"
CSS = WEB / "css" / "style.css"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_agent_assets_served_no_cache(client):
    for path in ("/static/js/agent.js", "/static/js/agent_view.js"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("cache-control") == "no-cache", path


def test_index_has_agent_panel_with_labels_and_live_region(client):
    html = client.get("/").text
    for token in (
        'id="panel-agent"',
        'role="tablist"',
        'for="agent-task"',
        'for="agent-mode"',
        'id="agent-live"',
        'aria-live="polite"',
        'id="agent-stop"',
        'id="agent-undo"',
        'id="agent-runs"',
    ):
        assert token in html, token
    # The live region is the only one for the agent panel.
    assert html.count('aria-live="polite"') >= 2  # the chat messages region already exists


def test_ui_handles_every_event_type():
    src = _read(AGENT_VIEW_JS)
    assert "EVENT_RENDERERS" in src
    for event_type in EVENT_FIELDS:
        assert re.search(rf"^\s*{re.escape(event_type)}:", src, re.M), event_type


def test_ui_calls_every_agent_route():
    agent = _read(AGENT_JS)
    for token in (
        "/agent/runs",
        "/decisions",
        "/mode",
        "/cancel",
        "/resume",
        "/discard",
        "/undo",
        "/agent/settings",
    ):
        assert token in agent, token
    assert "/events?after=" in _read(API_JS)


def test_css_has_reduced_motion_focus_visible_and_dark_tokens():
    css = _read(CSS)
    assert "prefers-reduced-motion" in css
    assert ":focus-visible" in css
    # One definition in the light :root and one in the dark block.
    assert css.count("--diff-add-bg:") == 2
    assert ".sr-only" in css


def test_ui_decision_body_has_only_ids_and_choices():
    agent = _read(AGENT_JS)
    match = re.search(r"const decision = \{([^}]*)\}", agent)
    assert match, "decision body literal not found"
    keys = []
    for part in match.group(1).split(","):
        part = part.strip()
        if part:
            keys.append(part.split(":", 1)[0].strip())
    assert keys == ["action_id", "choice", "hunks", "note"]
