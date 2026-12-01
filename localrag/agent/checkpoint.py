"""Per-run file checkpoints: snapshot each file before the agent first touches it, and undo the run on request.

Layout: base_dir/<run_id>/manifest.json and base_dir/<run_id>/files/<n>.bak. Never calls git.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from localrag.agent.contracts import AgentError, CheckpointEntry, UndoResult
from localrag.agent.sandbox import SandboxError, Workspace


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_of_file(path: Path) -> str | None:
    if not path.is_file() or path.is_symlink():
        return None
    return _sha(path.read_bytes())


class FileCheckpointer:  # implements contracts.Checkpointer
    def __init__(self, base_dir: Path, workspace: Workspace):
        self.base_dir = Path(base_dir)
        self.workspace = workspace

    # ---- manifest helpers ----
    def _dir(self, run_id: str) -> Path:
        return self.base_dir / run_id

    def _manifest_path(self, run_id: str) -> Path:
        return self._dir(run_id) / "manifest.json"

    def _load(self, run_id: str) -> dict[str, Any]:
        path = self._manifest_path(run_id)
        if not path.is_file():
            raise AgentError("NO_CHECKPOINT", "this run has no checkpoint")
        return json.loads(path.read_text(encoding="utf-8"))

    def _save(self, run_id: str, manifest: dict[str, Any]) -> None:
        data = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write(self._manifest_path(run_id), data, 0o600)

    # ---- contract ----
    def open(self, run_id: str) -> str:
        run_dir = self._dir(run_id)
        (run_dir / "files").mkdir(parents=True, exist_ok=True)
        if not self._manifest_path(run_id).is_file():
            self._save(run_id, {
                "run_id": run_id,
                "root": str(self.workspace.root),
                "created_at": datetime.now(UTC).isoformat(),
                "undone": False,
                "entries": [],
            })
        return str(run_dir)

    def before_write(self, run_id: str, rel: str) -> None:
        manifest = self._load(run_id)
        key = Path(rel).as_posix()
        if any(entry["path"] == key for entry in manifest["entries"]):
            return
        target = self.workspace.resolve_for_write(rel)
        entry: dict[str, Any] = {
            "path": key,
            "existed": False,
            "sha_before": None,
            "sha_after": None,
            "snapshot": None,
            "mode": None,
            "created_dirs": [],
        }
        if target.is_file():
            data = target.read_bytes()
            snapshot = f"{len(manifest['entries'])}.bak"
            _atomic_write(self._dir(run_id) / "files" / snapshot, data, 0o600)
            entry.update(existed=True, sha_before=_sha(data), snapshot=snapshot,
                         mode=os.stat(target).st_mode & 0o777)
        else:
            # Directories this write would create, outermost first, so undo can remove them again.
            current = self.workspace.root
            for part in Path(key).parts[:-1]:
                current = current / part
                if os.path.lexists(current):
                    continue
                entry["created_dirs"].append(current.relative_to(self.workspace.root).as_posix())
        manifest["entries"].append(entry)
        self._save(run_id, manifest)

    def after_write(self, run_id: str, rel: str, sha_after: str) -> None:
        manifest = self._load(run_id)
        key = Path(rel).as_posix()
        for entry in manifest["entries"]:
            if entry["path"] == key:
                entry["sha_after"] = sha_after
                self._save(run_id, manifest)
                return
        raise KeyError(f"no checkpoint entry for {key!r}")

    def entries(self, run_id: str) -> list[CheckpointEntry]:
        if not self._manifest_path(run_id).is_file():
            return []
        return [
            CheckpointEntry(
                path=entry["path"],
                existed=entry["existed"],
                sha_before=entry["sha_before"],
                sha_after=entry["sha_after"],
                snapshot=entry["snapshot"],
                mode=entry["mode"],
            )
            for entry in self._load(run_id)["entries"]
        ]

    def has(self, run_id: str) -> bool:
        return self._manifest_path(run_id).is_file()

    def undo(self, run_id: str, *, force: bool = False) -> UndoResult:
        manifest = self._load(run_id)
        if manifest.get("undone"):
            raise AgentError("ALREADY_UNDONE", "this run was already undone")
        if manifest["root"] != str(self.workspace.root):
            raise AgentError("UNDO_ROOT_MISMATCH", "this checkpoint belongs to another project folder")

        # Pass 1: detect files changed since the run; nothing is written here.
        targets: dict[str, Path | None] = {}
        conflicts: list[str] = []
        for entry in manifest["entries"]:
            path = entry["path"]
            try:
                target: Path | None = self.workspace.resolve_for_write(path)
            except SandboxError:
                target = None
            targets[path] = target
            if target is None:
                conflicts.append(path)
                continue
            # A run that never reached after_write leaves the file at its original content.
            expected = entry["sha_after"] if entry["sha_after"] is not None else entry["sha_before"]
            if _sha_of_file(target) != expected:
                conflicts.append(path)

        if conflicts and not force:
            raise AgentError("UNDO_CONFLICT", "files changed after this run; nothing was undone",
                             {"conflicts": conflicts})

        # Pass 2: restore in reverse order.
        restored: list[str] = []
        removed: list[str] = []
        for entry in reversed(manifest["entries"]):
            path = entry["path"]
            target = targets[path]
            if target is None:
                continue  # unsafe location, reported as a conflict and left alone
            if entry["existed"]:
                data = (self._dir(manifest["run_id"]) / "files" / entry["snapshot"]).read_bytes()
                mode = entry["mode"] if entry["mode"] is not None else 0o644
                _atomic_write(target, data, mode)
                restored.append(path)
            else:
                if target.is_file() and not target.is_symlink():
                    target.unlink()
                    removed.append(path)
                for rel_dir in reversed(entry.get("created_dirs", [])):
                    try:
                        (self.workspace.root / rel_dir).rmdir()
                    except OSError:
                        pass

        manifest["undone"] = True
        self._save(run_id, manifest)
        return UndoResult(restored=tuple(restored), removed=tuple(removed), conflicts=tuple(conflicts))
