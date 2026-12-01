"""Skill library: markdown playbooks the agent can list and load.

Sources, highest precedence first:
- project: `<root>/skills/*.md`, every file checked through `Workspace.resolve` (sandbox refusals apply).
- user: `user_dir/*.md`. Each file must be a regular file (no symlink) whose real path is directly inside
  the real path of `user_dir`.
- builtin: the `builtin_skills/` folder next to this module.

A skill with the same name in a higher source hides the lower one. Invalid files are skipped and recorded
in `FileSkillLibrary.warnings`; listing never raises.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, cast

import yaml

from localrag.agent.contracts import AgentError, Skill, SkillMeta
from localrag.agent.sandbox import SandboxError, Workspace

SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MAX_SKILL_BYTES = 20_000
MAX_FIELD_CHARS = 300
BUILTIN_DIR = Path(__file__).parent / "builtin_skills"
NO_SKILLS_TEXT = "(no skills installed)"


def parse_skill(text: str, origin: str) -> Skill:
    """Parse one skill file. Raises ValueError with a short reason when the file is invalid."""
    if origin not in ("project", "user", "builtin"):
        raise ValueError(f"unknown skill origin {origin!r}")
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        raise ValueError("missing frontmatter (the file must start with ---)")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError("frontmatter is not closed with ---")
    try:
        data = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise ValueError(f"frontmatter is not valid YAML: {exc.__class__.__name__}") from exc
    if not isinstance(data, dict):
        raise ValueError("frontmatter must be a mapping")

    values: dict[str, str] = {}
    for key in ("name", "description", "when_to_use"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"frontmatter field '{key}' is missing or empty")
        value = value.strip()
        if key != "name" and len(value) > MAX_FIELD_CHARS:
            raise ValueError(f"frontmatter field '{key}' is longer than {MAX_FIELD_CHARS} characters")
        values[key] = value
    if not SKILL_NAME.match(values["name"]):
        raise ValueError("name must be lowercase letters, digits and hyphens (max 64 characters)")

    body = "\n".join(lines[end + 1:]).strip()
    if not body:
        raise ValueError("the body (the steps) is empty")
    meta = SkillMeta(name=values["name"], description=values["description"],
                     when_to_use=values["when_to_use"], origin=cast(Literal["project", "user", "builtin"], origin))
    return Skill(meta=meta, body=body)


class FileSkillLibrary:
    """Implements `contracts.SkillLibrary` over the project, user and builtin skill folders."""

    def __init__(self, workspace: Workspace | None, *, project_dir: str = "skills",
                 user_dir: Path | None = None, builtin_dir: Path | None = None, max_skills: int = 100):
        self.workspace = workspace
        self.project_dir = project_dir
        self.user_dir = user_dir
        self.builtin_dir = builtin_dir if builtin_dir is not None else BUILTIN_DIR
        self.max_skills = max_skills
        self.warnings: list[str] = []

    def list(self) -> list[SkillMeta]:
        return [skill.meta for skill in self._visible()]

    def load(self, name: str) -> Skill:
        for skill in self._visible():
            if skill.meta.name == name:
                return skill
        raise AgentError("SKILL_NOT_FOUND", f"no skill named '{name}'")

    def index_text(self) -> str:
        skills = self._visible()
        if not skills:
            return NO_SKILLS_TEXT
        return "\n".join(f"- {s.meta.name}: {s.meta.description} Use when: {s.meta.when_to_use}"
                         for s in skills)

    # ---- internals ----

    def _visible(self) -> list[Skill]:
        """Every visible skill, sorted by name, capped at max_skills. Rescans the folders on each call."""
        self.warnings = []
        found: dict[str, Skill] = {}
        for origin, paths in (("project", self._project_files()),
                              ("user", self._user_files()),
                              ("builtin", self._builtin_files())):
            for path in paths:
                skill = self._load_file(path, origin)
                if skill is not None and skill.meta.name not in found:
                    found[skill.meta.name] = skill
        skills = [found[name] for name in sorted(found)]
        if len(skills) > self.max_skills:
            self.warnings.append(f"only the first {self.max_skills} skills are listed")
            skills = skills[:self.max_skills]
        return skills

    def _project_files(self) -> list[Path]:
        if self.workspace is None:
            return []
        try:
            base = self.workspace.resolve(self.project_dir)
        except SandboxError as exc:
            self.warnings.append(f"project skills folder skipped: {exc}")
            return []
        if not base.is_dir():
            return []
        files: list[Path] = []
        for entry in sorted(base.iterdir()):
            if not entry.name.endswith(".md"):
                continue
            try:
                real = self.workspace.resolve(f"{self.project_dir}/{entry.name}")
            except SandboxError as exc:
                self.warnings.append(f"project skill '{entry.name}' skipped: {exc}")
                continue
            if real.is_file():
                files.append(real)
        return files

    def _user_files(self) -> list[Path]:
        if self.user_dir is None or not Path(self.user_dir).is_dir():
            return []
        base = Path(self.user_dir)
        real_base = Path(os.path.realpath(base))
        files: list[Path] = []
        for entry in sorted(base.iterdir()):
            if not entry.name.endswith(".md"):
                continue
            if entry.is_symlink():
                self.warnings.append(f"user skill '{entry.name}' skipped: symbolic links are not allowed")
                continue
            real = Path(os.path.realpath(entry))
            if real.parent != real_base or not real.is_file():
                self.warnings.append(f"user skill '{entry.name}' skipped: it is outside the skills folder")
                continue
            files.append(real)
        return files

    def _builtin_files(self) -> list[Path]:
        base = Path(self.builtin_dir)
        if not base.is_dir():
            return []
        return [p for p in sorted(base.iterdir()) if p.name.endswith(".md") and p.is_file()]

    def _load_file(self, path: Path, origin: str) -> Skill | None:
        label = f"{origin} skill '{path.name}'"
        try:
            if path.stat().st_size > MAX_SKILL_BYTES:
                self.warnings.append(f"{label} skipped: larger than {MAX_SKILL_BYTES} bytes")
                return None
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self.warnings.append(f"{label} skipped: {exc.__class__.__name__}")
            return None
        try:
            skill = parse_skill(text, origin)
        except ValueError as exc:
            self.warnings.append(f"{label} skipped: {exc}")
            return None
        if skill.meta.name != path.stem:
            self.warnings.append(f"{label} skipped: name '{skill.meta.name}' must match the file name")
            return None
        return skill
