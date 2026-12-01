import pytest
from pydantic import ValidationError

from localrag.agent import tools as legacy
from localrag.agent.contracts import Mode, Role
from localrag.agent.sandbox import Workspace
from localrag.agent.toolset import TOOLSET, allowed_tools, arg_models, execute_read_tool

READ_AND_SEARCH = {"list_dir", "read_file", "grep", "find_symbol", "search_code", "list_skills", "load_skill"}


class FakeSearch:
    def __init__(self):
        self.calls = []

    def search_code(self, query, top_k=8):
        self.calls.append(("search_code", query, top_k))
        return "search hit"

    def find_symbol(self, name, kind="any", path="."):
        self.calls.append(("find_symbol", name, kind, path))
        return "definition"


def test_toolset_order_is_fixed():
    assert list(TOOLSET) == ["list_dir", "read_file", "grep", "find_symbol", "search_code", "list_skills",
                             "load_skill", "spawn_explorers", "propose_edit", "run_command"]


def test_plan_mode_has_no_write_or_command_tools():
    names = set(allowed_tools(Mode.PLAN, Role.PLANNER))
    assert names == READ_AND_SEARCH | {"spawn_explorers"}


def test_editor_in_manual_has_all_tools():
    assert set(allowed_tools(Mode.MANUAL, Role.EDITOR)) == set(TOOLSET)
    assert set(allowed_tools(Mode.AUTO, Role.EDITOR)) == set(TOOLSET)


def test_explorer_cannot_spawn_or_write():
    names = set(allowed_tools(Mode.AUTO, Role.EXPLORER))
    assert names == READ_AND_SEARCH
    assert not names & {"spawn_explorers", "propose_edit", "run_command"}


def test_reviewer_has_no_tools():
    for mode in Mode:
        assert allowed_tools(mode, Role.REVIEWER) == {}


def test_execute_read_tool_dispatch_and_refuses_write_tools(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    fake = FakeSearch()
    assert "x = 1" in execute_read_tool("read_file", {"path": "a.py"}, ws, fake)
    assert execute_read_tool("find_symbol", {"name": "main"}, ws, fake) == "definition"
    assert fake.calls == [("find_symbol", "main", "any", ".")]
    assert execute_read_tool("search_code", {"query": "x", "top_k": 3}, ws, fake) == "search hit"
    assert fake.calls[-1] == ("search_code", "x", 3)
    with pytest.raises(legacy.ToolError):
        execute_read_tool("propose_edit", {"path": "a.py", "blocks": [{"search": "", "replace": "y"}]}, ws, fake)
    with pytest.raises(legacy.ToolError):
        execute_read_tool("run_command", {"argv": ["ls"]}, ws, fake)
    with pytest.raises(legacy.ToolError):
        execute_read_tool("no_such_tool", {}, ws, fake)


def test_arg_models_forbid_extra():
    models = arg_models(allowed_tools(Mode.MANUAL, Role.EDITOR))
    assert set(models) == set(TOOLSET)
    with pytest.raises(ValidationError):
        models["grep"].model_validate({"pattern": "x", "why": "y"})
    with pytest.raises(ValidationError):
        models["run_command"].model_validate({"argv": ["ls"], "shell": True})
    assert models["spawn_explorers"].model_config["extra"] == "forbid"
