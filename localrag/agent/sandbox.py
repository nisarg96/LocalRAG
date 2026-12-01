"""Workspace sandbox: every path an agent tool touches is resolved and checked here.

Rules:
- Relative paths only, and the resolved real path (symlinks followed) must stay inside the workspace root.
- App data (`data/`) and version control internals (`.git/`) are never read. These refusals are checked on the
  real path, case-insensitively.
- Secret-looking files (.env, keys, credentials) are never read or listed, including through a symlink.
"""
from __future__ import annotations

import fnmatch
import os
from collections.abc import Sequence
from pathlib import Path

MAX_READ_BYTES = 1_000_000
REFUSED_DIRS = {".git", "data"}                      # never read, even by explicit path
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "data", "build", "dist",
             ".mypy_cache", ".pytest_cache", ".ruff_cache"}  # pruned while walking
SECRET_PATTERNS = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
                   "*.keychain*", "credentials*", "*secret*", "*.kdbx",
                   ".netrc", ".npmrc", ".pypirc", ".pgpass", ".git-credentials", ".aws", ".ssh", ".gnupg",
                   "*.db", "*.sqlite", "*.sqlite3", "config.local.yaml")


WRITE_REFUSED_DIRS = {d.lower() for d in REFUSED_DIRS | SKIP_DIRS}  # no write may touch these components
APP_REFUSAL = "that location belongs to the app and is never touched by the agent"


class SandboxError(Exception):
    """A path was refused. The message is safe to show to the model and to the user."""


def is_secret_name(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in SECRET_PATTERNS)


def is_binary(sample: bytes) -> bool:
    return b"\x00" in sample[:8192]


def _refusal(parts) -> str | None:
    """Reason a workspace-relative path is refused, or None. Directory names are compared case-insensitively
    (APFS is case-insensitive by default, so DATA/ is data/)."""
    for part in parts:
        if part.lower() in REFUSED_DIRS:
            return f"'{part}' is never read by the agent"
        if is_secret_name(part):
            return "secret-looking files are never read by the agent"
    return None


class Workspace:
    def __init__(self, root: Path, *, extra_refused: Sequence[Path] = ()):
        self.root = Path(os.path.realpath(root))
        if not self.root.is_dir():
            raise SandboxError("the project folder does not exist")
        self.extra_refused = tuple(Path(os.path.realpath(p)) for p in extra_refused)
        if any(_inside(self.root, base) for base in self.extra_refused):
            raise SandboxError("the project folder is inside an app folder")

    def is_refused_root(self, real: Path) -> bool:
        """True when a real path equals or lies inside one of the app-owned extra_refused roots."""
        return any(_inside(real, base) for base in self.extra_refused)

    def resolve(self, rel: str) -> Path:
        """Return the real path for a workspace-relative path, or raise SandboxError."""
        if not isinstance(rel, str) or "\x00" in rel:
            raise SandboxError("invalid path")
        if rel in ("", "."):
            return self.root
        candidate = Path(rel)
        if candidate.is_absolute() or rel.startswith("~"):
            raise SandboxError("absolute paths are not allowed; use a path relative to the project")
        real = Path(os.path.realpath(self.root / candidate))
        if real != self.root and self.root not in real.parents:
            raise SandboxError("path is outside the project")
        if self.is_refused_root(real):
            raise SandboxError(APP_REFUSAL)
        reason = _refusal(real.relative_to(self.root).parts)
        if reason:
            raise SandboxError(reason)
        return real

    def allows(self, path: Path) -> bool:
        """True when the real location of path (symlinks followed) is inside the root and not refused."""
        real = Path(os.path.realpath(path))
        if real != self.root and self.root not in real.parents:
            return False
        if self.is_refused_root(real):
            return False
        return _refusal(real.relative_to(self.root).parts) is None

    def resolve_for_write(self, rel: str) -> Path:
        """Return the absolute path a write may target, or raise SandboxError. The target may not exist yet, but
        no existing component may be a symlink or a non-regular file, no component may be a refused or
        secret-looking name, and the path may not leave the root or enter an app-owned root."""
        if not isinstance(rel, str) or "\x00" in rel:
            raise SandboxError("invalid path")
        if rel in ("", "."):
            raise SandboxError("the path must name a file")
        candidate = Path(rel)
        if candidate.is_absolute() or rel.startswith("~"):
            raise SandboxError("absolute paths are not allowed; use a path relative to the project")
        parts = candidate.parts
        if ".." in parts:
            raise SandboxError("path is outside the project")
        for part in parts:
            if part.lower() in WRITE_REFUSED_DIRS:
                raise SandboxError(f"'{part}' is never written by the agent")
            if is_secret_name(part):
                raise SandboxError("secret-looking files are never written by the agent")
        target = self.root.joinpath(*parts)
        current = self.root
        for part in parts:
            current = current / part
            if os.path.islink(current):
                raise SandboxError("symbolic links are never written by the agent")
            if not os.path.lexists(current):
                break
        if os.path.lexists(target) and not os.path.isfile(target):
            raise SandboxError("the path is not a regular file")
        if self.is_refused_root(Path(os.path.realpath(target))):
            raise SandboxError(APP_REFUSAL)
        return target

    def rel(self, real: Path) -> str:
        return real.relative_to(self.root).as_posix() if real != self.root else "."

    def walk_files(self, start: Path):
        """Yield (real file path) under start, pruning skipped and secret-looking names."""
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in SKIP_DIRS and d.lower() not in REFUSED_DIRS and not is_secret_name(d))
            for name in sorted(filenames):
                if is_secret_name(name):
                    continue
                path = Path(dirpath) / name
                if path.is_symlink() and not self.allows(path):
                    continue
                yield path


def _inside(path: Path, root: Path) -> bool:
    real = Path(os.path.realpath(path))
    return real == root or root in real.parents
