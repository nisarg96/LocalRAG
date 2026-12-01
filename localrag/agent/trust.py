"""Trust ledger helpers: which project files count as reviewed code, the manifest scanner, and the stat diff.

A command that can execute project code runs without approval only when every code-bearing file in the
workspace has a content hash equal to the hash the user has trusted for that path (see runner.AgentRun).
"""
from __future__ import annotations

import fnmatch
import hashlib
import importlib.machinery
import os
import sys
from collections.abc import Collection, Iterable
from pathlib import Path, PurePosixPath

from localrag.agent.commands import TEST_SETUP_NAMES, installed_dirs

CODE_SUFFIXES: tuple[str, ...] = tuple(dict.fromkeys(
    s.lower() for s in (*importlib.machinery.all_suffixes(), ".pyw", ".pyo", ".pth")))
CODE_NAMES = frozenset(TEST_SETUP_NAMES | {"pytest.toml", ".pytest.toml", ".coveragerc"})
DOCTEST_GLOB = "test*.txt"  # pytest's default --doctest-glob (E7)
# Invariant (test_prune_invariant): a directory may be pruned only if the sandbox write-denies it or the argv
# path rule refuses it. .git is refused; __pycache__ is write-denied and ignored with PYTHONPYCACHEPREFIX.
PRUNE_ANY = frozenset({".git", "__pycache__"})  # compared lower-case
MAX_SCAN_ENTRIES = 200_000


def is_code_bearing(rel: str) -> bool:
    name = PurePosixPath(rel).name.lower()
    return name.endswith(CODE_SUFFIXES) or name in CODE_NAMES or fnmatch.fnmatchcase(name, DOCTEST_GLOB)


def project_key(root: Path | str) -> str:
    return os.path.realpath(str(root)).lower()  # APFS is case-insensitive: one ledger per folder


def _real(path: Path | str) -> str:
    return os.path.realpath(str(path))


def _join(parent: str, name: str) -> str:
    return name if parent in ("", ".") else f"{parent}/{name}"


class ManifestScanner:
    """Hashes code-bearing files. Unchanged files are not re-hashed (stat cache)."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[tuple[int, int, int, int, int], str]] = {}

    def digest(self, path: Path) -> str:
        """sha256 hex of the bytes; 'link:<target>' for a symlink; 'unreadable' if it cannot be read.
        Cache key includes st_ctime_ns, which user code cannot set, so a forged mtime still re-hashes."""
        try:
            if os.path.islink(path):
                return "link:" + os.readlink(path)
            st = os.stat(path)
        except OSError:
            return "unreadable"
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        cached = self._cache.get(str(path))
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return "unreadable"
        self._cache[str(path)] = (key, digest)
        return digest

    def scan(self, root: Path, *, prune_top: Collection[str], extra: Iterable[str] = (),
             skip_real: Collection[str] = ()) -> dict[str, str] | None:
        """{rel: digest} for every code-bearing file, every directory symlink ('dirlink:<target>'), and every
        extra path that is a file. None when more than MAX_SCAN_ENTRIES entries were seen (the caller asks)."""
        root_s = os.fspath(root)
        skip = {s.lower() for s in skip_real}
        out: dict[str, str] = {}
        seen = 0
        for dirpath, dirnames, filenames in os.walk(root_s, followlinks=False):
            rel_dir = os.path.relpath(dirpath, root_s)
            rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
            top = rel_dir == ""
            kept: list[str] = []
            for d in dirnames:
                seen += 1
                if seen > MAX_SCAN_ENTRIES:
                    return None
                full = os.path.join(dirpath, d)
                rel = _join(rel_dir, d)
                if d.lower() in PRUNE_ANY or (top and d in prune_top):
                    continue
                if os.path.islink(full):
                    out[rel] = "dirlink:" + os.readlink(full)
                    continue  # never followed: pytest may follow it, so it is recorded as a whole
                if _real(full).lower() in skip:
                    continue
                kept.append(d)
            dirnames[:] = kept
            for f in filenames:
                seen += 1
                if seen > MAX_SCAN_ENTRIES:
                    return None
                rel = _join(rel_dir, f)
                if is_code_bearing(rel):
                    out[rel] = self.digest(Path(dirpath) / f)
        for rel in extra:
            full = os.path.join(root_s, rel)
            if os.path.isfile(full) or os.path.islink(full):
                out[rel] = self.digest(Path(full))
        return out


SCANNER = ManifestScanner()


def untrusted(manifest: dict[str, str], ledger: dict[str, str]) -> dict[str, str]:
    """Entries whose digest is not the one the user trusted for that path."""
    return {p: d for p, d in manifest.items() if ledger.get(p) != d}


def stat_snapshot(root: Path, prune_top: Collection[str]) -> dict[str, tuple[int, int, int, int]]:
    """(ino, size, mtime_ns, ctime_ns) of every file, with the same pruning as the scanner."""
    root_s = os.fspath(root)
    out: dict[str, tuple[int, int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root_s, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_s)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        top = rel_dir == ""
        dirnames[:] = [d for d in dirnames if d.lower() not in PRUNE_ANY and not (top and d in prune_top)]
        for f in filenames:
            full = os.path.join(dirpath, f)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            out[_join(rel_dir, f)] = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return out


def written_paths(before: dict[str, tuple[int, int, int, int]],
                  after: dict[str, tuple[int, int, int, int]]) -> list[str]:
    """Paths that are new or changed between two snapshots. Deletions are ignored."""
    return sorted(p for p, sig in after.items() if before.get(p) != sig)


_SUFFIXES = tuple(importlib.machinery.all_suffixes())


def shadows_module(rel: str) -> bool:
    """True when a file or package at the project root would shadow a stdlib or installed module name."""
    parts = PurePosixPath(rel).parts
    if len(parts) == 2 and parts[1] == "__init__.py":
        name = parts[0]
    elif len(parts) == 1:
        name = parts[0]
        for suffix in _SUFFIXES:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        else:
            return False
    else:
        return False
    if not name.isidentifier():
        return False
    if name in sys.stdlib_module_names:
        return True
    return importlib.machinery.PathFinder.find_spec(name, list(installed_dirs())) is not None
