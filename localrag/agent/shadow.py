"""Shadow copy of the project, used to check a proposed edit with a verify command before it touches the real tree.

The shadow lives under base_dir/<run_id>/. It is built from the workspace's walkable files (secrets,
data, dependencies and outside symlinks are skipped) and rebuilt before each verify, so verify always sees the
workspace as it is now. It never touches the real project.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from localrag.agent.contracts import AgentError, CommandResult, CommandRunner
from localrag.agent.sandbox import Workspace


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


class ShadowVerifier:  # implements contracts.Verifier
    def __init__(self, workspace: Workspace, base_dir: Path, runner: CommandRunner, *,
                 verify_argv: Sequence[str], timeout_s: float = 300.0,
                 max_files: int = 20000, max_bytes: int = 300_000_000):
        self.workspace = workspace
        self.base_dir = Path(base_dir)
        self.runner = runner
        self.verify_argv = tuple(verify_argv)
        self.timeout_s = timeout_s
        self.max_files = max_files
        self.max_bytes = max_bytes

    def shadow_root(self, run_id: str) -> Path:
        return self.base_dir / run_id

    def _building_root(self, run_id: str) -> Path:
        return self.base_dir / f"{run_id}.building"

    def available(self) -> bool:
        return bool(self.verify_argv)

    def _build(self, run_id: str) -> None:
        """Copy the walkable project into a temporary folder, then move it into place in one step."""
        building = self._building_root(run_id)
        shutil.rmtree(building, ignore_errors=True)
        building.mkdir(parents=True, exist_ok=True)
        files = 0
        total = 0
        try:
            for path in self.workspace.walk_files(self.workspace.root):
                if path.is_symlink() or not path.is_file():
                    continue
                size = path.stat().st_size
                files += 1
                total += size
                if files > self.max_files or total > self.max_bytes:
                    raise AgentError("SHADOW_TOO_LARGE", "the project is too large to verify edits in a copy",
                                     {"max_files": self.max_files, "max_bytes": self.max_bytes})
                rel = self.workspace.rel(path)
                dest = building / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
            os.replace(building, self.shadow_root(run_id))
        except BaseException:
            shutil.rmtree(building, ignore_errors=True)
            raise

    def _rebuild(self, run_id: str) -> None:
        shutil.rmtree(self.shadow_root(run_id), ignore_errors=True)
        self._build(run_id)

    async def verify(self, run_id: str, rel: str, new_content: str, *,
                     cancel=None) -> CommandResult:
        if not self.available():
            raise AgentError("VERIFY_UNAVAILABLE", "no verify command is configured")
        root = self.shadow_root(run_id)
        await asyncio.to_thread(self._rebuild, run_id)
        self.workspace.resolve_for_write(rel)  # the edit itself must be a writable project path
        dest = root.joinpath(*Path(rel).parts)
        existed = dest.is_file()
        prev = dest.read_bytes() if existed else None
        mode = (os.stat(dest).st_mode & 0o777) if existed else 0o644
        _atomic_write(dest, new_content.encode("utf-8"), mode)
        try:
            result = await self.runner.run(list(self.verify_argv), timeout_s=self.timeout_s, cwd=root,
                                           cancel=cancel)
        except BaseException:
            self._restore(dest, prev, mode)
            raise
        if result.exit_code != 0 or result.timed_out or result.cancelled:
            self._restore(dest, prev, mode)
        return result

    def _restore(self, dest: Path, prev: bytes | None, mode: int) -> None:
        if prev is None:
            try:
                dest.unlink()
            except FileNotFoundError:
                pass
        else:
            _atomic_write(dest, prev, mode)

    def discard(self, run_id: str) -> None:
        shutil.rmtree(self.shadow_root(run_id), ignore_errors=True)
        shutil.rmtree(self._building_root(run_id), ignore_errors=True)
