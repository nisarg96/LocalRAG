import hashlib
import json
import os

import pytest

from localrag.agent.checkpoint import FileCheckpointer
from localrag.agent.contracts import AgentError
from localrag.agent.sandbox import Workspace


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("VALUE = 1\n")
    (root / "app.py").write_text("print('hi')\n")
    return root


@pytest.fixture()
def ws(project):
    return Workspace(project)


@pytest.fixture()
def ckpt(tmp_path, ws):
    return FileCheckpointer(tmp_path / "ckpt", ws)


def _write(ckpt_, ws_, run_id, rel, new: bytes):
    ckpt_.before_write(run_id, rel)
    target = ws_.resolve_for_write(rel)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(new)
    ckpt_.after_write(run_id, rel, _sha(new))


def test_open_is_idempotent(ckpt, tmp_path):
    first = ckpt.open("run1")
    second = ckpt.open("run1")
    assert first == second
    assert os.path.isdir(first)
    manifests = list((tmp_path / "ckpt" / "run1").glob("manifest.json"))
    assert len(manifests) == 1
    assert ckpt.has("run1")


def test_before_write_snapshots_once(ckpt, project, tmp_path):
    ckpt.open("run1")
    original = (project / "app.py").read_bytes()
    ckpt.before_write("run1", "app.py")
    ckpt.before_write("run1", "app.py")
    baks = list((tmp_path / "ckpt" / "run1" / "files").glob("*.bak"))
    assert len(baks) == 1
    assert baks[0].read_bytes() == original
    entries = ckpt.entries("run1")
    assert len(entries) == 1
    assert entries[0].existed is True
    assert entries[0].sha_before == _sha(original)


def test_undo_restores_modified_and_removes_created(ckpt, ws, project):
    ckpt.open("run1")
    original = (project / "app.py").read_bytes()
    _write(ckpt, ws, "run1", "app.py", b"changed\n")
    _write(ckpt, ws, "run1", "newdir/sub/new.py", b"x = 1\n")

    result = ckpt.undo("run1")

    assert (project / "app.py").read_bytes() == original
    assert not (project / "newdir").exists()
    assert "app.py" in result.restored
    assert "newdir/sub/new.py" in result.removed
    assert result.conflicts == ()


def test_undo_conflict_changes_nothing(ckpt, ws, project):
    ckpt.open("run1")
    _write(ckpt, ws, "run1", "app.py", b"changed\n")
    _write(ckpt, ws, "run1", "new.py", b"new\n")
    (project / "app.py").write_bytes(b"user edit after the run\n")

    with pytest.raises(AgentError) as info:
        ckpt.undo("run1")

    assert info.value.code == "UNDO_CONFLICT"
    assert info.value.details["conflicts"] == ["app.py"]
    assert (project / "app.py").read_bytes() == b"user edit after the run\n"
    assert (project / "new.py").read_bytes() == b"new\n"
    assert ckpt.has("run1")


def test_undo_force_restores_and_reports_conflicts(ckpt, ws, project):
    ckpt.open("run1")
    original = (project / "app.py").read_bytes()
    _write(ckpt, ws, "run1", "app.py", b"changed\n")
    (project / "app.py").write_bytes(b"user edit\n")

    result = ckpt.undo("run1", force=True)

    assert (project / "app.py").read_bytes() == original
    assert result.conflicts == ("app.py",)
    assert "app.py" in result.restored


def test_second_undo_already_undone(ckpt, ws):
    ckpt.open("run1")
    _write(ckpt, ws, "run1", "app.py", b"changed\n")
    ckpt.undo("run1")
    with pytest.raises(AgentError) as info:
        ckpt.undo("run1")
    assert info.value.code == "ALREADY_UNDONE"


def test_undo_without_checkpoint(ckpt):
    with pytest.raises(AgentError) as info:
        ckpt.undo("missing")
    assert info.value.code == "NO_CHECKPOINT"


def test_undo_refuses_other_root(tmp_path, ckpt, ws):
    ckpt.open("run1")
    _write(ckpt, ws, "run1", "app.py", b"changed\n")
    other_root = tmp_path / "other"
    other_root.mkdir()
    other = FileCheckpointer(tmp_path / "ckpt", Workspace(other_root))

    with pytest.raises(AgentError) as info:
        other.undo("run1")

    assert info.value.code == "UNDO_ROOT_MISMATCH"
    assert (ws.root / "app.py").read_bytes() == b"changed\n"


def test_undo_restores_file_mode(ckpt, ws, project):
    target = project / "app.py"
    os.chmod(target, 0o600)
    ckpt.open("run1")
    _write(ckpt, ws, "run1", "app.py", b"changed\n")
    os.chmod(target, 0o644)  # the mode the user has now; undo must bring back 0o600

    ckpt.undo("run1")

    assert target.read_bytes() == b"print('hi')\n"
    assert (os.stat(target).st_mode & 0o777) == 0o600
    manifest = json.loads((ckpt.base_dir / "run1" / "manifest.json").read_text())
    assert manifest["entries"][0]["mode"] == 0o600
