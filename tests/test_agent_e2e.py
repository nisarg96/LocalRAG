"""End-to-end agent runs through the HTTP API with scripted model roles. Runs that execute a command or the shadow
verifier need /usr/bin/sandbox-exec and are skipped without it."""
import json
import os

import pytest

from localrag.agent.commands import SANDBOX_EXEC
from tests.conftest import HEADERS, ScriptedBackend, make_agent_app, wait_until

needs_sandbox = pytest.mark.skipif(not os.path.exists(SANDBOX_EXEC), reason="needs /usr/bin/sandbox-exec")
ORIGINAL = "def add(a, b):\n    return a + b\n"
ADD_LINE = "    return a + b"


def call(tool, **args):
    return json.dumps({"tool": tool, "args": args})


def final(text):
    return json.dumps({"final": text})


def start(client, task, mode):
    r = client.post("/api/agent/runs", json={"task": task, "mode": mode}, headers=HEADERS)
    assert r.status_code == 201, r.text
    return r.json()["run_id"]


def detail(client, run_id):
    r = client.get(f"/api/agent/runs/{run_id}", headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def status(client, run_id):
    return detail(client, run_id)["run"]["status"]


def wait_status(client, run_id, statuses, timeout=10.0):
    wait_until(lambda: status(client, run_id) in statuses, timeout=timeout)
    return status(client, run_id)


def wait_pending(client, run_id, timeout=10.0):
    wait_until(lambda: bool(detail(client, run_id)["pending"]), timeout=timeout)
    return detail(client, run_id)["pending"]


def events(client, run_id):
    r = client.get(f"/api/agent/runs/{run_id}/events?follow=0", headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()["events"]


def decide(client, run_id, action_id, choice="approve", hunks=None):
    body = {"action_id": action_id, "choice": choice}
    if hunks is not None:
        body["hunks"] = hunks
    return client.post(f"/api/agent/runs/{run_id}/decisions", json=body, headers=HEADERS)


def undo(client, run_id, force=False):
    return client.post(f"/api/agent/runs/{run_id}/undo", json={"force": force}, headers=HEADERS)


def edit_block(search, replace):
    return {"search": search, "replace": replace}


def manual_edit(client, search, replace):
    """A manual run whose one edit is approved; returns the run id once it is done."""
    client.backends["editor"] = ScriptedBackend([
        call("propose_edit", path="app.py", blocks=[edit_block(search, replace)], explanation="change"),
        final("edited"),
    ])
    run_id = start(client, "edit add", "manual")
    action = wait_pending(client, run_id)[0]
    assert decide(client, run_id, action["id"]).status_code == 200
    assert wait_status(client, run_id, {"done", "stopped", "failed"}) == "done"
    return run_id


def test_full_lifecycle_plan_manual_auto_undo(agent_client, agent_project):
    client = agent_client
    app_py = agent_project / "app.py"

    # 1. plan run: read only, no change, no checkpoint
    client.backends["planner"] = ScriptedBackend([call("read_file", path="app.py"), final("PLAN: read app")])
    plan_id = start(client, "plan the add function", "plan")
    assert wait_status(client, plan_id, {"done"}) == "done"
    assert app_py.read_text() == ORIGINAL
    assert detail(client, plan_id)["checkpoint"] is None

    # 2. manual run: one edit, approved by the user
    manual_id = manual_edit(client, ADD_LINE, ADD_LINE + "  # manual")
    assert "# manual" in app_py.read_text()

    # 3. auto run: the edit is verified in a shadow copy and applied without approval
    if os.path.exists(SANDBOX_EXEC):
        client.backends["editor"] = ScriptedBackend([
            call("propose_edit", path="app.py", blocks=[edit_block(ADD_LINE, ADD_LINE + "  # auto")],
                 explanation="docstring"),
            final("auto done"),
        ])
        auto_id = start(client, "auto edit", "auto")
        assert wait_status(client, auto_id, {"done", "stopped", "failed"}) == "done"
        assert "# auto" in app_py.read_text()
        undone_auto = undo(client, auto_id)
        assert undone_auto.status_code == 200, undone_auto.text

    # 4. undo the manual run: the original bytes come back
    undone = undo(client, manual_id)
    assert undone.status_code == 200, undone.text
    assert app_py.read_text() == ORIGINAL


def test_plan_run_end_to_end(agent_client, agent_project):
    client = agent_client
    client.backends["planner"] = ScriptedBackend([call("read_file", path="app.py"), final("PLAN: nothing")])
    run_id = start(client, "look", "plan")
    assert wait_status(client, run_id, {"done"}) == "done"
    assert (agent_project / "app.py").read_text() == ORIGINAL
    assert detail(client, run_id)["checkpoint"] is None


def test_manual_approve_edit_hunk_and_command(agent_client, agent_project):
    client = agent_client
    replies = [call("propose_edit", path="app.py", blocks=[
        edit_block("def add(a, b):", "def add(a, b):  # first"),
        edit_block(ADD_LINE, ADD_LINE + "  # second"),
    ], explanation="two blocks")]
    if os.path.exists(SANDBOX_EXEC):
        replies.append(call("run_command", argv=["python", "-m", "pytest", "-q"]))
    client.backends["editor"] = ScriptedBackend(replies + [final("checked")])
    run_id = start(client, "two hunks", "manual")
    pending = wait_pending(client, run_id)
    assert pending[0]["kind"] == "edit"
    assert len(pending[0]["payload"]["hunks"]) == 2
    assert decide(client, run_id, pending[0]["id"], hunks=[0]).status_code == 200
    text = (agent_project / "app.py").read_text()
    assert "# first" in text and "# second" not in text

    if os.path.exists(SANDBOX_EXEC):
        command = wait_pending(client, run_id)[0]
        assert decide(client, run_id, command["id"]).status_code == 200
        assert wait_status(client, run_id, {"done", "stopped", "failed"}) == "done"
        results = [e for e in events(client, run_id) if e["type"] == "command_result"]
        assert results and results[-1]["exit_code"] == 0
    assert wait_status(client, run_id, {"done", "stopped", "failed"}) == "done"
    audit = client.get(f"/api/agent/audit?run_id={run_id}", headers=HEADERS).json()["entries"]
    # RoleRouter.describe() labels MLX roles "mlx:<model>" even when a test factory supplies the backend (finding)
    assert any(e["mode"] == "manual" and e["role"] == "editor" for e in audit)


@needs_sandbox
def test_auto_run_verify_and_allowlist(agent_client, agent_project):
    client = agent_client
    client.backends["editor"] = ScriptedBackend([
        call("propose_edit", path="app.py", blocks=[edit_block("return a + b", "return a - b")], explanation="bad"),
        call("propose_edit", path="app.py", blocks=[edit_block(ADD_LINE, ADD_LINE + "  # ok")], explanation="doc"),
        call("run_command", argv=["python", "-m", "pytest", "-q"]),
        call("run_command", argv=["python", "-m", "ruff", "format"]),
        final("auto checked"),
    ])
    run_id = start(client, "auto", "auto")
    first = wait_pending(client, run_id)[0]  # pytest: app.py was auto-edited, so its content is not reviewed
    assert first["kind"] == "command" and "app.py" in str(first)
    assert decide(client, run_id, first["id"], choice="approve").status_code == 200
    action = wait_pending(client, run_id)[0]  # the ruff format command needs approval
    evs = events(client, run_id)
    verdicts = [e["ok"] for e in evs if e["type"] == "verify_result"]
    assert verdicts[:2] == [False, True]
    assert [e["type"] for e in evs].count("approval_required") == 2
    assert "test_add" in str(client.backends["editor"].seen[1])  # the failed verify is in the next model input
    assert action["kind"] == "command"
    assert decide(client, run_id, action["id"], choice="reject").status_code == 200
    assert wait_status(client, run_id, {"done", "stopped", "failed"}) == "done"
    text = (agent_project / "app.py").read_text()
    assert "# ok" in text and "a - b" not in text


def test_undo_restores_project(agent_client, agent_project):
    client = agent_client
    app_py = agent_project / "app.py"
    run_id = manual_edit(client, ADD_LINE, ADD_LINE + "  # undo me")
    assert "# undo me" in app_py.read_text()

    first = undo(client, run_id)
    assert first.status_code == 200, first.text
    assert app_py.read_text() == ORIGINAL
    again = undo(client, run_id)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "ALREADY_UNDONE"

    run_id = manual_edit(client, ADD_LINE, ADD_LINE + "  # conflict")
    app_py.write_text("def add(a, b):\n    return 0\n")  # changed outside the agent
    conflict = undo(client, run_id)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "UNDO_CONFLICT"
    forced = undo(client, run_id, force=True)
    assert forced.status_code == 200, forced.text
    assert app_py.read_text() == ORIGINAL


def test_mode_switch_mid_run(agent_client, agent_project):
    client = agent_client
    client.backends["editor"] = ScriptedBackend([
        call("propose_edit", path="app.py", blocks=[edit_block(ADD_LINE, ADD_LINE + "  # switch")], explanation="x"),
    ])
    client.backends["planner"] = ScriptedBackend([
        call("propose_edit", path="app.py", blocks=[edit_block(ADD_LINE, ADD_LINE + "  # switch")], explanation="x"),
        final("stayed in plan"),
    ])
    run_id = start(client, "switch", "manual")
    wait_pending(client, run_id)
    r = client.post(f"/api/agent/runs/{run_id}/mode", json={"mode": "plan"}, headers=HEADERS)
    assert r.status_code == 200, r.text
    assert wait_status(client, run_id, {"done", "stopped", "failed"}) == "done"
    assert (agent_project / "app.py").read_text() == ORIGINAL
    resolved = [e for e in events(client, run_id) if e["type"] == "approval_resolved"]
    assert resolved and resolved[0]["by"] == "mode_switch"
    assert "repair" in [e["type"] for e in events(client, run_id)]


def test_cancel_propagates_to_explorers(agent_client):
    client = agent_client
    client.backends["planner"] = ScriptedBackend([
        call("spawn_explorers", goals=["find add", "find tests", "find notes"]),
    ])
    client.backends["explorer"] = ScriptedBackend(
        [("delay", 0.05, '{"tool": "list_dir", "args": {}}')], repeat_last=True)
    run_id = start(client, "explore", "plan")
    wait_until(lambda: any(e["type"] == "subagent_started" for e in events(client, run_id)))
    assert client.post(f"/api/agent/runs/{run_id}/cancel", headers=HEADERS).status_code == 200
    assert wait_status(client, run_id, {"stopped", "done", "failed"}, timeout=3.0) == "stopped"
    finished = [e for e in events(client, run_id) if e["type"] == "subagent_finished"]
    assert finished and all(e["ok"] is False for e in finished)


def test_restart_then_resume_pending_approval(settings, agent_project):
    from fastapi.testclient import TestClient

    backends: dict[str, ScriptedBackend] = {}

    def factory(spec):
        return backends[spec.role.value]

    backends["editor"] = ScriptedBackend([
        call("propose_edit", path="app.py", blocks=[edit_block(ADD_LINE, ADD_LINE + "  # resumed")], explanation="x"),
        final("resumed and done"),
    ])
    base = f"http://127.0.0.1:{settings.server.port}"
    app1 = make_agent_app(settings, agent_project, factory)
    with TestClient(app1, base_url=base) as c1:
        run_id = start(c1, "resume me", "manual")
        action = wait_pending(c1, run_id)[0]
    # leaving the block shut the app down: the run is interrupted and its approval stays pending

    app2 = make_agent_app(settings, agent_project, factory)
    with TestClient(app2, base_url=base) as c2:
        before = detail(c2, run_id)
        assert before["run"]["status"] == "interrupted"
        assert len(before["pending"]) == 1
        r = c2.post(f"/api/agent/runs/{run_id}/resume", headers=HEADERS)
        assert r.status_code == 200, r.text
        wait_until(lambda: any(e["type"] == "approval_required" and e["action_id"] == action["id"]
                               for e in events(c2, run_id)))
        assert decide(c2, run_id, action["id"]).status_code == 200
        assert wait_status(c2, run_id, {"done", "stopped", "failed"}) == "done"
        names = [e["type"] for e in events(c2, run_id)]
        assert "edit_applied" in names
    assert "# resumed" in (agent_project / "app.py").read_text()


def test_history_list_and_detail_and_audit(agent_client):
    client = agent_client
    client.backends["planner"] = ScriptedBackend([final("PLAN: history")])
    run_id = start(client, "history", "plan")
    assert wait_status(client, run_id, {"done"}) == "done"

    runs = client.get("/api/agent/runs", headers=HEADERS).json()["runs"]
    assert any(run["id"] == run_id for run in runs)
    assert detail(client, run_id)["run"]["id"] == run_id

    evs = events(client, run_id)
    seqs = [e["seq"] for e in evs]
    assert seqs == list(range(1, len(seqs) + 1))

    audit = client.get(f"/api/agent/audit?run_id={run_id}", headers=HEADERS)
    assert audit.status_code == 200
    assert isinstance(audit.json()["entries"], list)


def test_skills_and_settings_routes(agent_client):
    client = agent_client
    skills = client.get("/api/agent/skills", headers=HEADERS).json()["skills"]
    assert sum(1 for s in skills if s["origin"] == "builtin") == 4

    settings_body = client.get("/api/agent/settings", headers=HEADERS).json()
    assert settings_body["default_mode"] == "manual"
    assert ["python", "-m", "pytest"] in settings_body["commands"]["allow"]


def test_decision_errors(agent_client, agent_project):
    client = agent_client
    client.backends["editor"] = ScriptedBackend([
        call("propose_edit", path="app.py", blocks=[edit_block(ADD_LINE, ADD_LINE + "  # e")], explanation="x"),
        final("ok"),
    ])
    client.backends["planner"] = ScriptedBackend([final("PLAN: other")])
    other = start(client, "other", "plan")
    assert wait_status(client, other, {"done"}) == "done"

    run_id = start(client, "decide", "manual")
    action = wait_pending(client, run_id)[0]

    wrong = decide(client, other, action["id"])
    assert wrong.status_code == 404
    assert wrong.json()["error"]["code"] == "ACTION_NOT_FOUND"

    bad = decide(client, run_id, action["id"], hunks=[9])
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "BAD_HUNKS"

    assert decide(client, run_id, action["id"]).status_code == 200
    twice = decide(client, run_id, action["id"])
    assert twice.status_code == 409
    assert twice.json()["error"]["code"] == "ACTION_RESOLVED"

    missing = client.get(f"/api/agent/runs/{'f' * 32}", headers=HEADERS)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "RUN_NOT_FOUND"
    assert wait_status(client, run_id, {"done", "stopped", "failed"}) == "done"


def test_skills_route_reads_user_folder(agent_client, tmp_path):
    agent_client.app.state.settings.agent.skills_user_dir = str(tmp_path)
    try:
        r = agent_client.get("/api/agent/skills", headers=HEADERS)
        assert r.status_code == 200, r.text
        assert sum(1 for s in r.json()["skills"] if s["origin"] == "builtin") == 4
    finally:
        agent_client.app.state.settings.agent.skills_user_dir = ""
