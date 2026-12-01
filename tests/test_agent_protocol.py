import pytest

from localrag.agent.protocol import Final, ProtocolError, ToolCall, parse_reply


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
