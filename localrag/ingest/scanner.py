"""Filesystem walk: skips hidden and dependency dirs, honours a root .gitignore, refuses symlinks that escape the root."""
from __future__ import annotations

import fnmatch
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import pathspec

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    "build", "dist", "target", "DerivedData", "Pods", ".build", ".idea", ".gradle",
    ".next", "Carthage",
}


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _gitignore_spec(root: Path) -> pathspec.PathSpec | None:
    gi = root / ".gitignore"
    if not gi.is_file():
        return None
    lines = gi.read_text(encoding="utf-8", errors="ignore").splitlines()
    return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def _under(path: str, roots: Sequence[str]) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def iter_files(
    root: Path,
    *,
    respect_gitignore: bool = True,
    excludes: Sequence[str] = (),
    includes: Sequence[str] = (),
    skip_roots: Sequence[Path] = (),
    errors: list[str] | None = None,
) -> Iterator[Path]:
    """Yield indexable files under root.

    includes: if non-empty, only files whose relative path or name matches one of these globs.
    skip_roots: directories never entered (used to keep the app's own data dir out of the index).
    errors: folders that could not be listed are appended here.
    """
    root = root.resolve()
    spec = _gitignore_spec(root) if respect_gitignore else None
    skip_real = [os.path.realpath(r) for r in skip_roots]

    def _on_error(exc: OSError) -> None:
        if errors is not None:
            errors.append(getattr(exc, "filename", None) or str(exc))

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_error):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".")
            and not _under(os.path.realpath(os.path.join(dirpath, d)), skip_real)
        )
        base = Path(dirpath)
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = base / name
            if path.is_symlink():
                target = Path(os.path.realpath(path))
                if not _inside(target, root) or not target.is_file():
                    continue
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if spec is not None and spec.match_file(rel):
                continue
            if any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(name, g) for g in excludes):
                continue
            if includes and not any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(name, g) for g in includes):
                continue
            yield path
