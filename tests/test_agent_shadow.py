import asyncio
import os

import pytest

from localrag.agent.contracts import AgentError, CommandResult, CommandTier
from localrag.agent.sandbox import Workspace
from localrag.agent.shadow import ShadowVerifier


class FakeRunner:
    """Implements CommandRunner. Records each call and returns a scripted result; never starts a subprocess."""

    def __init__(self, exit_code=0, timed_out=False, cancelled=False):
        self.calls = []
        self.exit_code = exit_code
        self.timed_out = timed_out
        self.cancelled = cancelled

    def classify(self, argv):
        return CommandTier.ALLOW

    def explain_refusal(self, argv):
        return ""

    async def run(self, argv, *, timeout_s=None, cwd=None, cancel=None):
        self.calls.append((tuple(argv), cwd))
        return CommandResult(argv=tuple(argv), exit_code=None if self.timed_out else self.exit_code,
                             timed_out=self.timed_out, cancelled=self.cancelled, output="", truncated=False,
                             duration_ms=1)


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "app.py").write_text("print('hi')\n")
    (root / "pkg" / "mod.py").write_text("VALUE = 1\n")
    (root / ".env").write_text("TOKEN=secret\n")
    (root / "data").mkdir()
    (root / "data" / "app.db").write_text("db")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.js").write_text("x")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.symlink(outside, root / "link.txt")
    return root


def _verifier(tmp_path, root, runner, **kwargs):
    ws = Workspace(root)
    opts = {"verify_argv": ("pytest", "-q")}
    opts.update(kwargs)
    return ShadowVerifier(ws, tmp_path / "shadow", runner, **opts)


def test_shadow_copy_skips_secrets_data_and_deps(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner())
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    root = shadow.shadow_root("run1")
    assert (root / "app.py").is_file()
    for absent in (".env", "data", "node_modules", ".git", "link.txt"):
        assert not (root / absent).exists(), absent


def test_verify_passes_keeps_new_content(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(exit_code=0))
    result = asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    assert result.exit_code == 0
    assert (shadow.shadow_root("run1") / "app.py").read_text() == "print('new')\n"
    assert (project / "app.py").read_text() == "print('hi')\n"


def test_verify_fails_restores_previous_content(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(exit_code=1))
    result = asyncio.run(shadow.verify("run1", "app.py", "print('broken'\n"))
    assert result.exit_code == 1
    assert (shadow.shadow_root("run1") / "app.py").read_text() == "print('hi')\n"

    result = asyncio.run(shadow.verify("run1", "new_file.py", "x = 1\n"))
    assert result.exit_code == 1
    assert not (shadow.shadow_root("run1") / "new_file.py").exists()


def test_verify_runs_in_shadow_cwd_with_configured_argv(tmp_path, project):
    runner = FakeRunner(exit_code=0)
    shadow = _verifier(tmp_path, project, runner, verify_argv=("ruff", "check", "."))
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    assert runner.calls == [(("ruff", "check", "."), shadow.shadow_root("run1"))]


def test_unavailable_without_verify_argv(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(), verify_argv=())
    assert shadow.available() is False
    with pytest.raises(AgentError):
        asyncio.run(shadow.verify("run1", "app.py", "x\n"))


def test_shadow_too_large(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(), max_files=1)
    with pytest.raises(AgentError) as info:
        asyncio.run(shadow.verify("run1", "app.py", "x\n"))
    assert info.value.code == "SHADOW_TOO_LARGE"


def test_discard_removes_copy(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner())
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    assert shadow.shadow_root("run1").is_dir()
    shadow.discard("run1")
    assert not shadow.shadow_root("run1").exists()


def test_verify_rebuilds_shadow_from_current_workspace(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(exit_code=0))
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    (project / "pkg" / "mod.py").write_text("VALUE = 2\n")
    (project / "new.py").write_text("y = 1\n")
    asyncio.run(shadow.verify("run1", "app.py", "print('newer')\n"))
    root = shadow.shadow_root("run1")
    assert (root / "pkg" / "mod.py").read_text() == "VALUE = 2\n"
    assert (root / "new.py").exists()


def test_verify_drops_unapplied_previous_edit(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(exit_code=0))
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    asyncio.run(shadow.verify("run1", "pkg/mod.py", "VALUE = 3\n"))
    root = shadow.shadow_root("run1")
    assert (root / "app.py").read_text() == "print('hi')\n"
    assert (root / "pkg" / "mod.py").read_text() == "VALUE = 3\n"


def test_verify_sees_deleted_workspace_file(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(exit_code=0))
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    (project / "pkg" / "mod.py").unlink()
    asyncio.run(shadow.verify("run1", "app.py", "print('newer')\n"))
    assert not (shadow.shadow_root("run1") / "pkg" / "mod.py").exists()


def test_rebuild_still_skips_secrets_and_data(tmp_path, project):
    shadow = _verifier(tmp_path, project, FakeRunner(exit_code=0))
    asyncio.run(shadow.verify("run1", "app.py", "print('new')\n"))
    (project / ".env.local").write_text("TOKEN=x\n")
    (project / "data" / "new.db").write_text("db")
    asyncio.run(shadow.verify("run1", "app.py", "print('newer')\n"))
    root = shadow.shadow_root("run1")
    assert not (root / ".env.local").exists()
    assert not (root / "data" / "new.db").exists()
