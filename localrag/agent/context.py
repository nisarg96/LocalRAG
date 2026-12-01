"""Context budget: count the prompt in tokens and elide the oldest tool results when it grows too large."""
from __future__ import annotations

from collections.abc import Callable, Sequence

MESSAGE_OVERHEAD_TOKENS = 4
_RESULT_PREFIX = "Result of "
_ELIDED_MARK = "[elided to save context;"


class ContextExhausted(Exception):
    """The prompt cannot be made to fit the budget even after eliding old tool results."""


def count_messages(messages: Sequence[dict[str, str]], count: Callable[[str], int]) -> int:
    return sum(count(message["content"]) + MESSAGE_OVERHEAD_TOKENS for message in messages)


class ContextBudget:
    def __init__(self, limit_tokens: int, count: Callable[[str], int], *, keep_last: int = 6):
        self.limit_tokens = limit_tokens
        self._count = count
        self.keep_last = keep_last

    def used(self, messages: Sequence[dict[str, str]]) -> int:
        return count_messages(messages, self._count)

    def fit(self, messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
        """Return (messages, 0) when within the limit. Otherwise return a copy with the oldest tool
        results elided, and the number elided. Index 0 (system), index 1 (task) and the last
        `keep_last` messages are never touched. Raises ContextExhausted when still over the limit."""
        if self.used(messages) <= self.limit_tokens:
            return messages, 0
        new = [dict(message) for message in messages]
        protected_tail = len(new) - self.keep_last
        elided = 0
        for index in range(2, max(protected_tail, 2)):
            message = new[index]
            if message["role"] != "user" or not message["content"].startswith(_RESULT_PREFIX):
                continue
            if _ELIDED_MARK in message["content"]:
                continue
            head, _, output = message["content"].partition("\n")
            tool = head[len(_RESULT_PREFIX):].rstrip(":")
            message["content"] = (f"{_RESULT_PREFIX}{tool}: {_ELIDED_MARK} {len(output)} chars. "
                                  "Call the tool again if you need it.]")
            elided += 1
            if self.used(new) <= self.limit_tokens:
                return new, elided
        raise ContextExhausted(
            f"the conversation needs {self.used(new)} tokens; the limit is {self.limit_tokens}")
