"""Archive reader for zip and tar (.tar, .tgz, .tar.gz). Members are read into memory; nothing is extracted to disk.

Guards: member count, total uncompressed size, zip compression ratio, zip-slip and absolute paths,
encrypted zip members, and tar links/devices. This module reads one level; the pipeline expands nested
archives up to ingest.archives.max_depth.
An archive that trips a whole-archive guard is rejected with ArchiveRejected. A damaged member is skipped;
a damaged archive is rejected.
"""
from __future__ import annotations

import io
import lzma
import re
import tarfile
import zipfile
import zlib
from dataclasses import dataclass

MB = 1024 * 1024
TAR_SUFFIXES = (".tar", ".tgz", ".tar.gz")


class ArchiveRejected(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class ArchiveLimits:
    max_members: int = 10000
    max_total_mb: int = 2048
    max_ratio: int = 100
    max_member_mb: int = 50


def archive_kind(name: str) -> str | None:
    low = name.lower()
    if low.endswith(".zip"):
        return "zip"
    if low.endswith(TAR_SUFFIXES):
        return "tar"
    return None


def safe_member_name(name: str) -> str | None:
    """Return a clean relative member path, or None if the member must be skipped (zip-slip, absolute, hidden)."""
    n = name.replace("\\", "/")
    if not n or n.endswith("/") or n.startswith("/") or re.match(r"^[A-Za-z]:", n):
        return None
    parts = n.split("/")
    if any(p in ("..", "") for p in parts):
        return None
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return None
    return n


def iter_members(name: str, data: bytes, limits: ArchiveLimits) -> list[tuple[str, bytes]]:
    kind = archive_kind(name)
    if kind is None:
        raise ArchiveRejected("not an archive")
    try:
        if kind == "zip":
            return _zip_members(data, limits)
        return _tar_members(data, limits)
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, zlib.error, lzma.LZMAError,
            NotImplementedError, OSError) as exc:
        raise ArchiveRejected("corrupt archive") from exc  # backstop; ArchiveRejected itself passes through


def _check_totals(count: int, total: int, limits: ArchiveLimits) -> None:
    if count > limits.max_members:
        raise ArchiveRejected(f"more than {limits.max_members} members")
    if total > limits.max_total_mb * MB:
        raise ArchiveRejected(f"uncompressed size above {limits.max_total_mb} MB")


def _zip_members(data: bytes, limits: ArchiveLimits) -> list[tuple[str, bytes]]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ArchiveRejected("corrupt zip") from exc
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        _check_totals(len(infos), sum(i.file_size for i in infos), limits)
        out: list[tuple[str, bytes]] = []
        for info in infos:
            if info.file_size and (info.compress_size == 0 or info.file_size / info.compress_size > limits.max_ratio):
                raise ArchiveRejected("suspicious compression ratio")
            if info.flag_bits & 0x1:  # encrypted member
                continue
            safe = safe_member_name(info.filename)
            if safe is None:
                continue
            try:
                with zf.open(info) as fh:
                    body = fh.read(limits.max_member_mb * MB + 1)
            except (zipfile.BadZipFile, EOFError, NotImplementedError, zlib.error, OSError):
                continue  # one damaged or unsupported member is skipped; the rest of the archive is still read
            if len(body) > limits.max_member_mb * MB:
                continue
            out.append((safe, body))
        return out


def _tar_members(data: bytes, limits: ArchiveLimits) -> list[tuple[str, bytes]]:
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
    except tarfile.TarError as exc:
        raise ArchiveRejected("corrupt tar") from exc
    with tf:
        try:
            files = [m for m in tf.getmembers() if m.isfile()]
        except (tarfile.TarError, EOFError, zlib.error, lzma.LZMAError, OSError) as exc:
            raise ArchiveRejected("corrupt tar") from exc
        _check_totals(len(files), sum(m.size for m in files), limits)
        out: list[tuple[str, bytes]] = []
        for member in files:
            safe = safe_member_name(member.name)
            if safe is None or member.size > limits.max_member_mb * MB:
                continue
            try:
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                body = fh.read()
            except (tarfile.TarError, EOFError, zlib.error, lzma.LZMAError, OSError):
                continue  # one damaged member is skipped
            out.append((safe, body))
        return out
