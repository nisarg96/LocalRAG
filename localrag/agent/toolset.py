"""The agent's tool catalogue: which tools exist, the modes and roles that may use them, and how read tools run."""
from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from localrag.agent import tools as legacy
from localrag.agent.contracts import CodeSearch, Mode, Role
from localrag.agent.sandbox import Workspace


class ToolKind(str, enum.Enum):
    READ = "read"
    SEARCH = "search"
    SKILL = "skill"
    EDIT = "edit"
    COMMAND = "command"
    SUBAGENT = "subagent"


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FindSymbolArgs(_Args):
    name: str = Field(..., min_length=1, max_length=100)
    kind: Literal["any", "function", "class", "variable"] = "any"
    path: str = Field(".", max_length=500)


class SearchCodeArgs(_Args):
    query: str = Field(..., min_length=1, max_length=300)
    top_k: int = Field(8, ge=1, le=20)


class ListSkillsArgs(_Args):
    pass


class LoadSkillArgs(_Args):
    name: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")


class EditBlockArgs(_Args):
    search: str = Field(..., max_length=20000)
    replace: str = Field(..., max_length=20000)


class ProposeEditArgs(_Args):
    path: str = Field(..., min_length=1, max_length=500)
    blocks: list[EditBlockArgs] = Field(..., min_length=1, max_length=8)
    explanation: str = Field("", max_length=500)


class RunCommandArgs(_Args):
    argv: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field(..., min_length=1, max_length=32)
    timeout_s: int | None = Field(None, ge=1, le=600)


class SpawnExplorersArgs(_Args):
    goals: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field(..., min_length=1, max_length=4)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    kind: ToolKind
    modes: frozenset[Mode]
    roles: frozenset[Role]


_ALL_MODES: frozenset[Mode] = frozenset(Mode)
_WRITE_MODES: frozenset[Mode] = frozenset({Mode.MANUAL, Mode.AUTO})
_READ_ROLES: frozenset[Role] = frozenset({Role.PLANNER, Role.EXPLORER, Role.EDITOR})
_SUBAGENT_ROLES: frozenset[Role] = frozenset({Role.PLANNER, Role.EDITOR})
_EDITOR_ONLY: frozenset[Role] = frozenset({Role.EDITOR})

TOOLSET: dict[str, ToolSpec] = {
    "list_dir": ToolSpec("list_dir", legacy.TOOLS["list_dir"].description, legacy.ListDirArgs,
                         ToolKind.READ, _ALL_MODES, _READ_ROLES),
    "read_file": ToolSpec("read_file", legacy.TOOLS["read_file"].description, legacy.ReadFileArgs,
                          ToolKind.READ, _ALL_MODES, _READ_ROLES),
    "grep": ToolSpec("grep", legacy.TOOLS["grep"].description, legacy.GrepArgs,
                     ToolKind.READ, _ALL_MODES, _READ_ROLES),
    "find_symbol": ToolSpec(
        "find_symbol",
        "Find where a function, class or variable is defined. Faster than grep for definitions.",
        FindSymbolArgs, ToolKind.SEARCH, _ALL_MODES, _READ_ROLES),
    "search_code": ToolSpec(
        "search_code",
        "Search the project by meaning and keywords; returns the best matching line ranges. "
        "Use this before reading whole files.",
        SearchCodeArgs, ToolKind.SEARCH, _ALL_MODES, _READ_ROLES),
    "list_skills": ToolSpec(
        "list_skills", "List the available skills (name, description, when to use).",
        ListSkillsArgs, ToolKind.SKILL, _ALL_MODES, _READ_ROLES),
    "load_skill": ToolSpec(
        "load_skill", "Load one skill's steps. Follow them for the task.",
        LoadSkillArgs, ToolKind.SKILL, _ALL_MODES, _READ_ROLES),
    "spawn_explorers": ToolSpec(
        "spawn_explorers",
        "Send up to 4 read-only helpers to investigate separate questions in parallel. "
        "Each returns a short summary and file references.",
        SpawnExplorersArgs, ToolKind.SUBAGENT, _ALL_MODES, _SUBAGENT_ROLES),
    "propose_edit": ToolSpec(
        "propose_edit",
        "Change one file with search/replace blocks. Each search must match the file exactly once "
        "(copy from read_file without line numbers). For a new file use one block with an empty search.",
        ProposeEditArgs, ToolKind.EDIT, _WRITE_MODES, _EDITOR_ONLY),
    "run_command": ToolSpec(
        "run_command",
        "Run a project command from the allowlist (argv list, no shell), e.g. "
        "[\"python\",\"-m\",\"pytest\",\"-q\",\"tests/test_x.py\"].",
        RunCommandArgs, ToolKind.COMMAND, _WRITE_MODES, _EDITOR_ONLY),
}

_READ_KINDS = frozenset({ToolKind.READ, ToolKind.SEARCH})


def allowed_tools(mode: Mode, role: Role) -> dict[str, ToolSpec]:
    """The tools offered to this mode and role, in TOOLSET order."""
    return {name: spec for name, spec in TOOLSET.items() if mode in spec.modes and role in spec.roles}


def arg_models(specs: Mapping[str, ToolSpec]) -> dict[str, type[BaseModel]]:
    return {name: spec.args for name, spec in specs.items()}


def execute_read_tool(name: str, args: dict, workspace: Workspace, search: CodeSearch) -> str:
    """Run a read or search tool synchronously. Raises ToolError for unknown or non-read tools."""
    spec = TOOLSET.get(name)
    if spec is None:
        raise legacy.ToolError(f"unknown tool '{name}'. Available: {', '.join(sorted(TOOLSET))}")
    if spec.kind not in _READ_KINDS:
        raise legacy.ToolError(f"'{name}' is not a read tool and cannot run here")
    if spec.kind is ToolKind.READ:
        return legacy.run_tool(name, args, workspace)
    try:
        parsed = spec.args.model_validate(args)
    except ValidationError as exc:
        raise legacy.ToolError(f"bad arguments for {name}: {_short_errors(exc)}") from exc
    if isinstance(parsed, FindSymbolArgs):
        return search.find_symbol(parsed.name, parsed.kind, parsed.path)
    assert isinstance(parsed, SearchCodeArgs)
    return search.search_code(parsed.query, parsed.top_k)


def _short_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "arguments"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)
