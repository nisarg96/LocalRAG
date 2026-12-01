"""Exact-match edits inside the workspace sandbox.

prepare() reads and validates a proposal without writing anything. render() shows the result for any subset of
blocks. apply() re-checks the file hash and then writes atomically.
"""
from __future__ import annotations

import difflib
import hashlib
import os
import stat
import tempfile
from collections.abc import Sequence
from pathlib import Path

from localrag.agent.contracts import AgentError, AppliedEdit, EditBlock, EditProposal, PreparedEdit
from localrag.agent.sandbox import SandboxError, Workspace

MAX_EDIT_FILE_BYTES = 1_000_000
NEW_FILE_MODE = 0o644


class EditRejected(AgentError):
    """A proposal was refused. The code is one of the EDIT_* codes; the message is safe to show the model."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _normalise(text: str, newline: str) -> str:
    text = text.replace("\r\n", "\n")
    return text.replace("\n", newline) if newline != "\n" else text


def locate(content: str, search: str) -> tuple[int, int]:
    """Return the [start, end) span of the single exact match of search, or raise EditRejected."""
    if search == "":
        raise EditRejected("EDIT_NOT_FOUND", "empty search text")
    positions = []
    start = content.find(search)
    while start != -1:
        positions.append(start)
        start = content.find(search, start + 1)  # overlapping matches count, so ambiguity is never missed
    if not positions:
        raise EditRejected("EDIT_NOT_FOUND", "search text not found")
    if len(positions) > 1:
        raise EditRejected("EDIT_AMBIGUOUS", f"search text matches {len(positions)} times",
                           {"count": len(positions)})
    return positions[0], positions[0] + len(search)


def closest_hint(content: str, search: str) -> str:
    """'closest line N: <text>' for the line most similar to the first non-empty line of search, or ''."""
    target = next((line.strip() for line in search.split("\n") if line.strip()), "")
    if not target:
        return ""
    lines = content.replace("\r\n", "\n").split("\n")
    best_index, best_ratio = -1, 0.0
    for index, line in enumerate(lines):
        ratio = difflib.SequenceMatcher(None, target, line.strip()).ratio()
        if ratio > best_ratio:
            best_index, best_ratio = index, ratio
    if best_index < 0:
        return ""
    return f"closest line {best_index + 1}: {lines[best_index].rstrip()[:200]}"


def unified(path: str, before: str, after: str, context: int = 3) -> str:
    return "".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        fromfile=f"a/{path}", tofile=f"b/{path}", n=context))


def render_text(original: str, spans: Sequence[tuple[int, int]], blocks: Sequence[EditBlock],
                selected: Sequence[int]) -> str:
    """Original text with the replace text of the selected blocks substituted at their spans."""
    chosen = set(selected)
    parts: list[str] = []
    pos = 0
    for index in sorted(range(len(spans)), key=lambda k: spans[k][0]):
        start, end = spans[index]
        parts.append(original[pos:start])
        parts.append(blocks[index].replace if index in chosen else original[start:end])
        pos = end
    parts.append(original[pos:])
    return "".join(parts)


def _select(count: int, hunks: Sequence[int] | None) -> list[int]:
    if hunks is None:
        return list(range(count))
    chosen = list(hunks)
    if not chosen or len(set(chosen)) != len(chosen) or any(not 0 <= h < count for h in chosen):
        raise AgentError("BAD_HUNKS", f"hunks must be a non-empty list of unique indices from 0 to {count - 1}")
    return sorted(chosen)


def _atomic_write(target: Path, data: bytes, mode: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class EditEngine:  # implements contracts.EditService
    def __init__(self, workspace: Workspace, *, max_file_bytes: int = MAX_EDIT_FILE_BYTES):
        self.workspace = workspace
        self.max_file_bytes = max_file_bytes

    def _target(self, path: str) -> Path:
        try:
            return self.workspace.resolve_for_write(path)
        except SandboxError as exc:
            raise EditRejected("EDIT_REFUSED", str(exc)) from exc

    def prepare(self, proposal: EditProposal) -> PreparedEdit:
        target = self._target(proposal.path)
        rel = target.relative_to(self.workspace.root).as_posix()
        blocks = proposal.blocks
        if not blocks:
            raise EditRejected("EDIT_NOOP", "the proposal has no blocks")
        if not target.exists():
            if len(blocks) != 1 or blocks[0].search != "":
                raise EditRejected("EDIT_MISSING", f"{rel} does not exist. To create it, give exactly one block "
                                                   "with empty search")
            after = _normalise(blocks[0].replace, "\n")
            if after == "":
                raise EditRejected("EDIT_NOOP", "creating an empty file changes nothing")
            hunk = unified(rel, "", after)
            return PreparedEdit(path=rel, existed=False, sha_before=None, original="", newline="\n",
                                blocks=(EditBlock(search="", replace=after),), spans=((0, 0),),
                                hunks=(hunk,), diff=hunk)
        if any(block.search == "" for block in blocks):
            raise EditRejected("EDIT_EXISTS", f"{rel} already exists. To change an existing file, give the exact "
                                              "text to replace")
        size = target.stat().st_size
        if size > self.max_file_bytes:
            raise EditRejected("EDIT_TOO_LARGE", f"{rel} is {size} bytes; the limit for edits is "
                                                 f"{self.max_file_bytes}")
        data = target.read_bytes()
        if b"\x00" in data:
            raise EditRejected("EDIT_ENCODING", f"{rel} looks binary; only UTF-8 text files can be edited")
        try:
            original = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise EditRejected("EDIT_ENCODING", f"{rel} is not valid UTF-8 text") from exc
        newline = detect_newline(original)
        normalised = tuple(EditBlock(search=_normalise(b.search, newline), replace=_normalise(b.replace, newline))
                           for b in blocks)
        if all(b.search == b.replace for b in normalised):
            raise EditRejected("EDIT_NOOP", "every block replaces text with the same text")
        spans = [self._locate_block(original, block.search, index, rel) for index, block in enumerate(normalised)]
        ordered = sorted(spans)
        for (_, prev_end), (next_start, _) in zip(ordered, ordered[1:]):
            if next_start < prev_end:
                raise EditRejected("EDIT_OVERLAP", f"blocks overlap in {rel}; merge them into one block")
        count = len(normalised)
        hunks = tuple(unified(rel, original, render_text(original, spans, normalised, [i])) for i in range(count))
        diff = unified(rel, original, render_text(original, spans, normalised, range(count)))
        return PreparedEdit(path=rel, existed=True, sha_before=sha256_bytes(data), original=original,
                            newline=newline, blocks=normalised, spans=tuple(spans), hunks=hunks, diff=diff)

    @staticmethod
    def _locate_block(original: str, search: str, index: int, rel: str) -> tuple[int, int]:
        try:
            return locate(original, search)
        except EditRejected as exc:
            if exc.code == "EDIT_AMBIGUOUS":
                raise EditRejected("EDIT_AMBIGUOUS", f"block {index}: search text matches "
                                                     f"{exc.details.get('count', 0)} times; include more "
                                                     "surrounding lines so it matches once") from exc
            hint = closest_hint(original, search)
            tail = f"{hint}. " if hint else ""
            raise EditRejected("EDIT_NOT_FOUND", f"block {index}: search text not found in {rel}. {tail}Copy the "
                                                 "text exactly from read_file output, without the line-number "
                                                 "prefix.") from exc

    def render(self, prepared: PreparedEdit, hunks: Sequence[int] | None = None) -> str:
        selected = _select(len(prepared.blocks), hunks)
        return render_text(prepared.original, prepared.spans, prepared.blocks, selected)

    def apply(self, prepared: PreparedEdit, hunks: Sequence[int] | None = None) -> AppliedEdit:
        selected = _select(len(prepared.blocks), hunks)
        target = self._target(prepared.path)
        if prepared.existed:
            if not target.is_file() or sha256_bytes(target.read_bytes()) != prepared.sha_before:
                raise EditRejected("EDIT_STALE", f"{prepared.path} changed after it was read; read it again and retry")
            mode = stat.S_IMODE(target.stat().st_mode)
        else:
            if target.exists():
                raise EditRejected("EDIT_STALE", f"{prepared.path} was created after the edit was prepared")
            mode = NEW_FILE_MODE
        text = render_text(prepared.original, prepared.spans, prepared.blocks, selected)
        data = text.encode("utf-8")
        _atomic_write(target, data, mode)
        return AppliedEdit(path=prepared.path, sha_before=prepared.sha_before, sha_after=sha256_bytes(data),
                           applied_hunks=tuple(selected), diff=unified(prepared.path, prepared.original, text))

    def write_into(self, root: Path, rel: str, content: str) -> None:
        """Atomically write content to rel under root (used by the shadow verifier), with the same path rules."""
        try:
            target = Workspace(root).resolve_for_write(rel)
        except SandboxError as exc:
            raise EditRejected("EDIT_REFUSED", str(exc)) from exc
        mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else NEW_FILE_MODE
        _atomic_write(target, content.encode("utf-8"), mode)
