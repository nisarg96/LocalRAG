"""The tool-call protocol. A model reply must be one JSON object: a tool call or a final answer.

    {"tool": "read_file", "args": {"path": "localrag/api/app.py", "start": 1, "end": 40}}
    {"final": "Goal: ...\\nSteps: 1. ..."}

Anything else is a protocol error. The loop tells the model what was wrong and asks again, so a
malformed call is never executed.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Union

from pydantic import BaseModel, ValidationError

from localrag.agent.contracts import FileRef, Finding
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


_SUMMARY_MAX = 1200
_FILES_MAX = 10
_FILES_HEADER = re.compile(r"^\s*FILES:\s*$", re.MULTILINE)
_FILE_LINE = re.compile(
    r"^\s*-\s+(?P<path>[^\s:]+)(?::(?P<lines>\d+(?:-\d+)?))?"
    r"(?:\s*(?:—|\s-\s)\s*(?P<why>.*?))?\s*$"
)


def parse_action(text: str, allowed: Mapping[str, type[BaseModel]]) -> Action:
    """Strict parser for the tool-agent protocol. `allowed` maps each usable tool name to its args model."""
    obj = _first_object(text)
    if obj is None:
        raise ProtocolError("reply must be one JSON object, for example "
                            '{"tool": "<name>", "args": {...}} or {"final": "..."}')
    keys = set(obj)
    if "final" in keys:
        extra = sorted(keys - {"final"})
        if extra:
            raise ProtocolError(f"unexpected key {extra[0]!r}; a final answer has only the \"final\" key")
        final = obj["final"]
        if not isinstance(final, str) or not final.strip():
            raise ProtocolError('"final" must be a non-empty string')
        return Final(text=final.strip())
    if "tool" in keys:
        extra = sorted(keys - {"tool", "args"})
        if extra:
            raise ProtocolError(f"unexpected key {extra[0]!r}; use only the \"tool\" and \"args\" keys")
        name = obj["tool"]
        if not isinstance(name, str) or name not in allowed:
            raise ProtocolError(f"tool {name!r} is not available here. "
                                f"Allowed: {', '.join(sorted(allowed)) or 'none'}")
        args = obj.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ProtocolError('"args" must be a JSON object')
        try:
            model = allowed[name].model_validate(args)
        except ValidationError as exc:
            raise ProtocolError(f"bad arguments for {name}: {_short_errors(exc)}") from exc
        return ToolCall(tool=name, args=model.model_dump(exclude_none=True))
    raise ProtocolError('the object needs a "tool" key or a "final" key')


def parse_findings(text: str, *, agent_id: str, goal: str, steps: int) -> Finding:
    """Read an explorer's final text: `SUMMARY: ...` then optional `FILES:` lines. Free text is accepted."""
    body = text.strip()
    if "SUMMARY:" not in body:
        return Finding(agent_id=agent_id, goal=goal, ok=True, summary=body[:_SUMMARY_MAX], files=(), steps=steps)
    after = body.split("SUMMARY:", 1)[1]
    header = _FILES_HEADER.search(after)
    summary_text = after[:header.start()] if header else after
    files_text = after[header.end():] if header else ""
    refs: list[FileRef] = []
    for line in files_text.splitlines():
        match = _FILE_LINE.match(line)
        if match is None:
            continue
        refs.append(FileRef(path=match.group("path"), lines=match.group("lines") or "",
                            why=(match.group("why") or "").strip()))
        if len(refs) >= _FILES_MAX:
            break
    return Finding(agent_id=agent_id, goal=goal, ok=True, summary=summary_text.strip()[:_SUMMARY_MAX],
                   files=tuple(refs), steps=steps)


def parse_review(text: str) -> tuple[Literal["ok", "concerns"], str]:
    """Read a reviewer reply `{"verdict": "ok"|"concerns", "notes": str}`. Anything else is 'concerns'."""
    obj = _first_object(text)
    if obj is not None and obj.get("verdict") in ("ok", "concerns") and isinstance(obj.get("notes"), str):
        return obj["verdict"], obj["notes"]
    return "concerns", "the reviewer reply could not be read"


def _short_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "arguments"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)
