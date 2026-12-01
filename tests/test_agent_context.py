import re

import pytest

from localrag.agent.context import MESSAGE_OVERHEAD_TOKENS, ContextBudget, ContextExhausted, count_messages
from localrag.agent.contracts import Mode
from localrag.agent.prompts import mode_message, repair_message, system_prompt, tool_result_message
from localrag.agent.toolset import TOOLSET


def words(text: str) -> int:
    return len(text.split())


def test_system_prompt_is_stable_and_mode_free():
    text = system_prompt("- skill-a: does things")
    assert text == system_prompt("- skill-a: does things")
    assert "[mode:" not in text
    assert re.search(r"\b(plan|manual|auto)\b", text, re.IGNORECASE) is None
    assert re.search(r"\d{4}-\d{2}-\d{2}", text) is None


def test_system_prompt_lists_every_tool_and_skills():
    text = system_prompt("- skill-a: does things")
    for name in TOOLSET:
        assert f"- {name}:" in text
    assert "- skill-a: does things" in text


def test_count_messages_counts_every_role():
    messages = [
        {"role": "system", "content": "aa bb"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d e f"},
        repair_message("bad json"),
        tool_result_message("grep", "one two"),
    ]
    expected = sum(words(m["content"]) + MESSAGE_OVERHEAD_TOKENS for m in messages)
    assert count_messages(messages, words) == expected
    assert ContextBudget(1000, words).used(messages) == expected
    assert expected == (2 + 4) + (1 + 4) + (3 + 4) + (words(messages[3]["content"]) + 4) \
        + (words(messages[4]["content"]) + 4)


def _big(n: int) -> str:
    return "x " * n


def test_fit_elides_oldest_tool_results_first():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        tool_result_message("read_file", _big(100)),
        tool_result_message("grep", _big(100)),
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "done"},
    ]
    original = [dict(m) for m in messages]
    budget = ContextBudget(ContextBudget(10_000, words).used(messages) - 1, words, keep_last=2)
    new, elided = budget.fit(messages)
    assert elided == 1
    assert new[2]["content"].startswith("Result of read_file: [elided to save context; ")
    assert new[3] == original[3]
    assert messages == original  # the input list is not mutated


def test_fit_never_touches_system_task_or_recent():
    messages = [
        {"role": "system", "content": "Result of grep:\n" + _big(200)},
        {"role": "user", "content": "Result of grep:\n" + _big(200)},
        tool_result_message("read_file", _big(100)),
        {"role": "assistant", "content": "a"},
        tool_result_message("grep", _big(100)),
    ]
    budget = ContextBudget(ContextBudget(10_000, words).used(messages) - 1, words, keep_last=2)
    new, elided = budget.fit(messages)
    assert elided == 1
    assert new[0] == messages[0]
    assert new[1] == messages[1]
    assert new[4] == messages[4]
    assert new[2]["content"].startswith("Result of read_file: [elided")


def test_fit_raises_when_cannot_fit():
    messages = [
        {"role": "system", "content": _big(500)},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "reply"},
    ]
    with pytest.raises(ContextExhausted):
        ContextBudget(10, words).fit(messages)


def test_fit_returns_input_when_within_limit():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    result, elided = ContextBudget(1000, words).fit(messages)
    assert result is messages
    assert elided == 0


def test_mode_message_mentions_mode():
    for mode in Mode:
        message = mode_message(mode)
        assert message["role"] == "user"
        assert mode.value in message["content"]
    assert mode_message(Mode.AUTO, changed_by="user")["content"].endswith("(changed by the user)")
