from __future__ import annotations

import os
from pathlib import Path

import pytest

from localrag.agent import trust
from localrag.agent.sandbox import REFUSED_DIRS
from localrag.agent.trust import (
    PRUNE_ANY,
    ManifestScanner,
    is_code_bearing,
    shadows_module,
    stat_snapshot,
    untrusted,
    written_paths,
)


@pytest.mark.parametrize("rel", [
    "app.py", "pkg/m.pyc", "ext.cpython-312-darwin.so", "x.abi3.so", "foo.pth", "conftest.py", "pyproject.toml",
    "pytest.ini", ".coveragerc", "tests/test_notes.txt", "APP.PY",
])
def test_is_code_bearing_true(rel):
    assert is_code_bearing(rel)


@pytest.mark.parametrize("rel", ["README.md", "notes.txt", "data.json", "requirements.txt"])
def test_is_code_bearing_false(rel):
    assert not is_code_bearing(rel)


def _touch(path: Path, text: str = "x = 1\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_scan_sees_files_walk_files_skips(tmp_path):
    root = tmp_path / "root"
    for rel in ("tests/test_secret_rotation.py", "build/x.py", "node_modules/a/b.py", "sub/data/conftest.py",
                "sub/.venv/x.py", ".pytest_cache/x/test_a.py", ".ruff_cache/x.py"):
        _touch(root / rel)
    for rel in (".git/hooks/x.py", "pkg/__pycache__/m.cpython-312.pyc", "data/x.py", ".venv/lib/x.py"):
        _touch(root / rel)
    (root / ".venv" / "pyvenv.cfg").write_text("home = x\n")
    manifest = ManifestScanner().scan(root, prune_top={".venv", "data"})
    assert manifest is not None
    for rel in ("tests/test_secret_rotation.py", "build/x.py", "node_modules/a/b.py", "sub/data/conftest.py",
                "sub/.venv/x.py", ".pytest_cache/x/test_a.py", ".ruff_cache/x.py"):
        assert rel in manifest
    for rel in (".git/hooks/x.py", "pkg/__pycache__/m.cpython-312.pyc", "data/x.py", ".venv/lib/x.py"):
        assert rel not in manifest


def test_prune_invariant():
    for name in PRUNE_ANY:
        assert name in {d.lower() for d in REFUSED_DIRS} or name == "__pycache__", name


def test_scan_records_symlinks(tmp_path):
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    _touch(root / "real" / "m.py")
    os.symlink(root / "real", root / "linkdir")
    os.symlink(root / "real" / "m.py", root / "conftest.py")
    manifest = ManifestScanner().scan(root, prune_top=())
    assert manifest["linkdir"].startswith("dirlink:")
    assert manifest["conftest.py"].startswith("link:")
    assert "linkdir/m.py" not in manifest  # directory symlinks are not followed


def test_digest_rehashes_when_content_changes_with_forged_mtime(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("x = 1\n")
    scanner = ManifestScanner()
    first = scanner.digest(f)
    old = os.stat(f)
    f.write_text("x = 2\n")  # same size
    os.utime(f, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert scanner.digest(f) != first


def test_scan_returns_none_when_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(trust, "MAX_SCAN_ENTRIES", 3)
    for i in range(5):
        _touch(tmp_path / f"m{i}.py")
    assert ManifestScanner().scan(tmp_path, prune_top=()) is None


def test_scan_extra_paths_are_hashed(tmp_path):
    _touch(tmp_path / "notes.md", "hi\n")
    manifest = ManifestScanner().scan(tmp_path, prune_top=(), extra=["notes.md", "missing.txt"])
    assert set(manifest) == {"notes.md"}


def test_untrusted_and_written_paths(tmp_path):
    assert untrusted({"a.py": "1", "b.py": "2"}, {"a.py": "1", "b.py": "x"}) == {"b.py": "2"}
    assert untrusted({"c.py": "1"}, {}) == {"c.py": "1"}
    _touch(tmp_path / "keep.py")
    _touch(tmp_path / "gone.py")
    before = stat_snapshot(tmp_path, prune_top=())
    (tmp_path / "gone.py").unlink()
    _touch(tmp_path / "new.py")
    (tmp_path / "keep.py").write_text("changed\n")
    after = stat_snapshot(tmp_path, prune_top=())
    assert written_paths(before, after) == ["keep.py", "new.py"]


@pytest.mark.parametrize("rel, expected", [
    ("json.py", True), ("pytest.py", True), ("pytest/__init__.py", True),
    ("pkg/json.py", False), ("myapp.py", False),
])
def test_shadows_module(rel, expected):
    assert shadows_module(rel) is expected
