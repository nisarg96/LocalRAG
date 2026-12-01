import pytest

from localrag.agent.contracts import FileRef, Mode, Role
from localrag.agent.protocol import (Final, ProtocolError, ToolCall, parse_action, parse_findings,
                                     parse_reply, parse_review)
from localrag.agent.toolset import allowed_tools, arg_models


def test_tool_call_plain_json():
    act = parse_reply('{"tool": "read_file", "args": {"path": "a.py"}}')
    assert act == ToolCall(tool="read_file", args={"path": "a.py"})


def test_tool_call_inside_code_fence_and_prose():
    text = 'Let me look.\n```json\n{"tool": "list_dir", "args": {"path": "."}}\n```'
    assert parse_reply(text) == ToolCall(tool="list_dir", args={"path": "."})


def test_missing_args_defaults_to_empty():
    assert parse_reply('{"tool": "list_dir"}') == ToolCall(tool="list_dir", args={})


def test_final_answer():
    assert parse_reply('{"final": "Goal: x"}') == Final(text="Goal: x")


@pytest.mark.parametrize("text", [
    "just prose, no json",
    '{"tool": "rm_rf", "args": {}}',
    '{"tool": "read_file", "args": "a.py"}',
    '{"final": ""}',
    '{"final": 5}',
    '{"hello": "world"}',
    '{"tool": 3}',
])
def test_invalid_replies_raise(text):
    with pytest.raises(ProtocolError):
        parse_reply(text)


def test_first_object_wins_and_broken_braces_are_skipped():
    text = 'note {not json} then {"final": "done"} and {"tool": "grep", "args": {}}'
    assert parse_reply(text) == Final(text="done")


def test_parse_action_validates_args_schema():
    allowed = arg_models(allowed_tools(Mode.PLAN, Role.PLANNER))
    with pytest.raises(ProtocolError, match="start"):
        parse_action('{"tool": "read_file", "args": {"path": "a.py", "start": 0}}', allowed)


def test_parse_action_rejects_tool_not_allowed_in_mode():
    allowed = arg_models(allowed_tools(Mode.PLAN, Role.PLANNER))
    with pytest.raises(ProtocolError, match="read_file") as info:
        parse_action('{"tool": "propose_edit", "args": {"path": "a.py", "blocks": []}}', allowed)
    assert "run_command" not in str(info.value)


def test_parse_action_rejects_extra_top_level_keys():
    allowed = arg_models(allowed_tools(Mode.PLAN, Role.PLANNER))
    text = '{"tool": "grep", "args": {"pattern": "x"}, "why": "x"}'
    with pytest.raises(ProtocolError, match="why"):
        parse_action(text, allowed)


def test_parse_action_returns_defaults_filled():
    allowed = arg_models(allowed_tools(Mode.PLAN, Role.PLANNER))
    act = parse_action('{"tool": "grep", "args": {"pattern": "def main"}}', allowed)
    assert act == ToolCall(tool="grep", args={"pattern": "def main", "path": ".", "ignore_case": False,
                                              "max_matches": 50})


def test_parse_action_final_and_garbage():
    allowed = arg_models(allowed_tools(Mode.PLAN, Role.PLANNER))
    assert parse_action('{"final": "done"}', allowed) == Final(text="done")
    with pytest.raises(ProtocolError):
        parse_action("no json here", allowed)
    with pytest.raises(ProtocolError):
        parse_action('{"final": "done", "tool": "grep"}', allowed)


def test_parse_findings_structured():
    text = ("SUMMARY: Auth lives in the app factory.\n"
            "FILES:\n"
            "- localrag/api/app.py:10-40 — middleware\n"
            "- localrag/config.py - settings\n"
            "- localrag/agent/tools.py")
    finding = parse_findings(text, agent_id="explorer-1", goal="find auth", steps=3)
    assert finding.ok is True
    assert finding.agent_id == "explorer-1"
    assert finding.goal == "find auth"
    assert finding.steps == 3
    assert finding.summary == "Auth lives in the app factory."
    assert finding.files == (
        FileRef(path="localrag/api/app.py", lines="10-40", why="middleware"),
        FileRef(path="localrag/config.py", lines="", why="settings"),
        FileRef(path="localrag/agent/tools.py", lines="", why=""),
    )


def test_parse_findings_free_text():
    finding = parse_findings("  the answer is in grep  ", agent_id="explorer-2", goal="g", steps=1)
    assert finding.ok is True
    assert finding.summary == "the answer is in grep"
    assert finding.files == ()


def test_parse_review_ok_and_garbage():
    assert parse_review('{"verdict": "ok", "notes": "fine"}') == ("ok", "fine")
    assert parse_review('{"verdict": "concerns", "notes": "bad"}') == ("concerns", "bad")
    expected = ("concerns", "the reviewer reply could not be read")
    assert parse_review("looks good to me") == expected
    assert parse_review('{"verdict": "maybe", "notes": "x"}') == expected
