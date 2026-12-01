"""The tool-call protocol. A model reply must be one JSON object: a tool call or a final answer.

    {"tool": "read_file", "args": {"path": "localrag/api/app.py", "start": 1, "end": 40}}
    {"final": "Goal: ...\\nSteps: 1. ..."}

Anything else is a protocol error. The loop tells the model what was wrong and asks again, so a
malformed call is never executed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Union

from localrag.agent.tools import TOOLS


class ProtocolError(Exception):
    """A reply could not be read as exactly one action. The message is shown to the model."""


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict


@dataclass(frozen=True)
class Final:
    text: str


Action = Union[ToolCall, Final]
_DECODER = json.JSONDecoder()


def parse_reply(text: str) -> Action:
    obj = _first_object(text)
    if obj is None:
        raise ProtocolError("reply must be one JSON object, for example "
                            '{"tool": "list_dir", "args": {"path": "."}} or {"final": "..."}')
    if "tool" in obj:
        name = obj.get("tool")
        if not isinstance(name, str) or name not in TOOLS:
            raise ProtocolError(f"unknown tool {name!r}. Available: {', '.join(sorted(TOOLS))}")
        args = obj.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ProtocolError('"args" must be a JSON object')
        return ToolCall(tool=name, args=args)
    if "final" in obj:
        final = obj.get("final")
        if not isinstance(final, str) or not final.strip():
            raise ProtocolError('"final" must be a non-empty string')
        return Final(text=final.strip())
    raise ProtocolError('the object needs a "tool" key or a "final" key')


def _first_object(text: str) -> dict | None:
    """The first JSON object in the reply. Code fences are allowed around it."""
    start = 0
    while True:
        brace = text.find("{", start)
        if brace < 0:
            return None
        try:
            obj, _ = _DECODER.raw_decode(text, brace)
        except json.JSONDecodeError:
            start = brace + 1
            continue
        if isinstance(obj, dict):
            return obj
        start = brace + 1
