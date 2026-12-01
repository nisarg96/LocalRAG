"""Read-only agent tools. Each tool validates its arguments, stays inside the workspace, and caps its output."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from localrag.agent.sandbox import (MAX_READ_BYTES, REFUSED_DIRS, SKIP_DIRS, SandboxError, Workspace,
                                    is_binary, is_secret_name)

MAX_OUTPUT_CHARS = 6000
MAX_READ_LINES = 400
MAX_LIST_ENTRIES = 200
MAX_GREP_FILE_BYTES = 1_000_000


class ToolError(Exception):
    """A tool could not run. The message goes back to the model as the tool result."""


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListDirArgs(_Args):
    path: str = Field(".", max_length=500, description="folder relative to the project root")


class ReadFileArgs(_Args):
    path: str = Field(..., max_length=500, description="file relative to the project root")
    start: int = Field(1, ge=1, description="first line to show (1-based)")
    end: int | None = Field(None, ge=1, description="last line to show; at most 400 lines per call")


class GrepArgs(_Args):
    pattern: str = Field(..., min_length=1, max_length=200, description="Python regular expression")
    path: str = Field(".", max_length=500, description="folder or file relative to the project root")
    ignore_case: bool = False
    max_matches: int = Field(50, ge=1, le=200)
    glob: str | None = Field(None, max_length=100, description="file name filter, e.g. *.py")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable[[Workspace, BaseModel], str]


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [output truncated at {MAX_OUTPUT_CHARS} characters]"


def _list_dir(ws: Workspace, args: ListDirArgs) -> str:
    try:
        target = ws.resolve(args.path)
    except SandboxError as exc:
        raise ToolError(str(exc)) from exc
    if not target.is_dir():
        raise ToolError(f"not a folder: {args.path}")
    entries = []
    for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if child.name in SKIP_DIRS or is_secret_name(child.name) or child.name.lower() in REFUSED_DIRS:
            continue
        if child.is_symlink() and not ws.allows(child):
            continue  # a link out of the project is hidden, the same as it is refused for reads
        entries.append(child.name + ("/" if child.is_dir() else ""))
        if len(entries) >= MAX_LIST_ENTRIES:
            entries.append(f"... [stopped at {MAX_LIST_ENTRIES} entries]")
            break
    return _truncate(f"{ws.rel(target)}/\n" + "\n".join(entries) if entries else f"{ws.rel(target)}/ (empty)")


def _read_file(ws: Workspace, args: ReadFileArgs) -> str:
    try:
        target = ws.resolve(args.path)
    except SandboxError as exc:
        raise ToolError(str(exc)) from exc
    if not target.is_file():
        raise ToolError(f"not a file: {args.path}")
    size = target.stat().st_size
    if size > MAX_READ_BYTES:
        raise ToolError(f"file is {size} bytes; the limit is {MAX_READ_BYTES}")
    raw = target.read_bytes()
    if is_binary(raw):
        raise ToolError("binary file; only text files can be read")
    lines = raw.decode("utf-8", errors="replace").splitlines()
    total = len(lines)
    if args.start > total and total > 0:
        raise ToolError(f"start line {args.start} is past the end of the file ({total} lines)")
    last = min(args.end or args.start + MAX_READ_LINES - 1, total, args.start + MAX_READ_LINES - 1)
    numbered = [f"{i:>5}| {lines[i - 1]}" for i in range(args.start, last + 1)]
    header = f"{ws.rel(target)} (lines {args.start}-{last} of {total})"
    return _truncate(header + "\n" + "\n".join(numbered))


def _grep(ws: Workspace, args: GrepArgs) -> str:
    try:
        flags = re.IGNORECASE if args.ignore_case else 0
        pattern = re.compile(args.pattern, flags)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}") from exc
    try:
        start = ws.resolve(args.path)
    except SandboxError as exc:
        raise ToolError(str(exc)) from exc
    files = [start] if start.is_file() else list(ws.walk_files(start))
    hits: list[str] = []
    for path in files:
        if args.glob and not _name_matches(path.name, args.glob):
            continue
        try:
            if path.stat().st_size > MAX_GREP_FILE_BYTES:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if is_binary(raw):
            continue
        for number, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{ws.rel(path)}:{number}: {line.strip()[:200]}")
                if len(hits) >= args.max_matches:
                    hits.append(f"... [stopped at {args.max_matches} matches]")
                    return _truncate("\n".join(hits))
    if not hits:
        return "no matches"
    return _truncate("\n".join(hits))


def _name_matches(name: str, glob: str) -> bool:
    import fnmatch

    return fnmatch.fnmatch(name, glob)


TOOLS: dict[str, Tool] = {
    "list_dir": Tool(
        "list_dir", "List the files and folders in a project folder. Skips dependencies, git and secret files.",
        ListDirArgs, _list_dir),
    "read_file": Tool(
        "read_file", "Read lines of a text file in the project, with line numbers. Up to 400 lines per call.",
        ReadFileArgs, _read_file),
    "grep": Tool(
        "grep", "Search project text files for a regular expression. Returns file:line matches.",
        GrepArgs, _grep),
}


def run_tool(name: str, raw_args: dict, ws: Workspace) -> str:
    """Validate arguments and run one tool. Raises ToolError with a message the model can act on."""
    tool = TOOLS.get(name)
    if tool is None:
        raise ToolError(f"unknown tool '{name}'. Available: {', '.join(sorted(TOOLS))}")
    try:
        args = tool.args.model_validate(raw_args)
    except ValidationError as exc:
        raise ToolError(f"bad arguments for {name}: {_short_errors(exc)}") from exc
    return tool.run(ws, args)


def _short_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "arguments"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)
