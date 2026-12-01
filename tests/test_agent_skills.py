from __future__ import annotations

import re

import pytest

from localrag.agent.contracts import AgentError
from localrag.agent.sandbox import Workspace
from localrag.agent.skills import MAX_SKILL_BYTES, FileSkillLibrary, parse_skill
from localrag.config import ROOT

BUILTIN_NAMES = ["add-api-route", "add-loader", "write-test", "fix-failing-test"]
VALID = (
    "---\n"
    "name: {name}\n"
    "description: Does a thing.\n"
    "when_to_use: When a thing is needed.\n"
    "---\n"
    "1. Do the first step.\n"
)


def _write(path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_builtin_skills_parse_and_list():
    library = FileSkillLibrary(None)
    metas = library.list()
    assert [m.name for m in metas] == sorted(BUILTIN_NAMES)
    assert {m.origin for m in metas} == {"builtin"}
    assert library.warnings == []


@pytest.mark.parametrize("text", [
    "name: x\ndescription: d\nwhen_to_use: w\n---\nbody\n",
    "---\nname: x\nwhen_to_use: w\n---\nbody\n",
    "---\nname: x\ndescription: d\n---\nbody\n",
    "---\nname: x\ndescription: d\nwhen_to_use: w\n---\n   \n",
])
def test_parse_skill_requires_frontmatter_fields(text):
    with pytest.raises(ValueError):
        parse_skill(text, "user")


def test_name_must_match_file_stem(tmp_path):
    builtin = tmp_path / "builtin"
    _write(builtin / "other-name.md", VALID.format(name="first-name"))
    library = FileSkillLibrary(None, builtin_dir=builtin)
    assert library.list() == []
    assert any("must match the file name" in w for w in library.warnings)


def test_project_overrides_user_overrides_builtin(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    user = tmp_path / "user"
    builtin = tmp_path / "builtin"
    _write(builtin / "shared.md", VALID.format(name="shared").replace("Does a thing.", "builtin text"))
    _write(user / "shared.md", VALID.format(name="shared").replace("Does a thing.", "user text"))
    _write(root / "skills" / "shared.md", VALID.format(name="shared").replace("Does a thing.", "project text"))
    library = FileSkillLibrary(Workspace(root), user_dir=user, builtin_dir=builtin)
    assert library.load("shared").meta.origin == "project"
    assert "project text" in library.load("shared").meta.description

    (root / "skills" / "shared.md").unlink()
    library = FileSkillLibrary(Workspace(root), user_dir=user, builtin_dir=builtin)
    assert library.load("shared").meta.origin == "user"
    assert "user text" in library.load("shared").meta.description


def test_project_skills_respect_sandbox(tmp_path):
    root = tmp_path / "proj"
    outside = _write(tmp_path / "outside.md", VALID.format(name="evil"))
    (root / "skills").mkdir(parents=True)
    (root / "skills" / "evil.md").symlink_to(outside)
    library = FileSkillLibrary(Workspace(root), builtin_dir=tmp_path / "none")
    assert "evil" not in [m.name for m in library.list()]
    assert library.warnings


def test_user_dir_symlink_outside_skipped(tmp_path):
    user = tmp_path / "user"
    user.mkdir()
    outside = _write(tmp_path / "outside.md", VALID.format(name="linked"))
    (user / "linked.md").symlink_to(outside)
    library = FileSkillLibrary(None, user_dir=user, builtin_dir=tmp_path / "none")
    assert library.list() == []
    assert any("linked.md" in w for w in library.warnings)


def test_oversized_skill_skipped_with_warning(tmp_path):
    builtin = tmp_path / "builtin"
    big = VALID.format(name="big") + "x" * (MAX_SKILL_BYTES + 1)
    _write(builtin / "big.md", big)
    library = FileSkillLibrary(None, builtin_dir=builtin)
    assert library.list() == []
    assert any("larger than" in w for w in library.warnings)


def test_load_unknown_raises():
    with pytest.raises(AgentError) as info:
        FileSkillLibrary(None).load("no-such-skill")
    assert info.value.code == "SKILL_NOT_FOUND"


def test_index_text_lists_every_skill():
    library = FileSkillLibrary(None)
    lines = library.index_text().splitlines()
    assert len(lines) == len(BUILTIN_NAMES)
    for meta in library.list():
        assert any(line.startswith(f"- {meta.name}: ") and " Use when: " in line for line in lines)


def test_builtin_skills_reference_real_paths():
    path_pattern = re.compile(r"(?:localrag|tests)/[\w./-]+")
    library = FileSkillLibrary(None)
    for meta in library.list():
        text = library.load(meta.name).body
        for match in path_pattern.findall(text):
            rel = match.rstrip("./")
            assert (ROOT / rel).exists(), f"{meta.name} mentions missing path {rel}"
