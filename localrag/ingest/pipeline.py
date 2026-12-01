"""Index pipeline for one source: scan -> diff -> load -> chunk -> embed -> per-document transaction -> safe prune.

Safety rules:
- Pruning only runs after a complete, uncancelled scan of a readable root.
- A missing or unreadable root marks the source 'unavailable' and deletes nothing.
- Each document is written in its own transaction (chunks, vectors, FTS are kept in sync by triggers).
- Changing the embedding model or pipeline version forces a full reindex.
- Archives (zip/tar) are expanded in memory into child documents (parent_id = archive). Children are
  replaced whenever the archive changes, so removed members disappear.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from localrag import db
from localrag.config import Settings
from localrag.ingest.archives import ArchiveLimits, ArchiveRejected, archive_kind, iter_members
from localrag.ingest.loaders import LoadOptions, LoadSkip, Segment, load_segments, supported
from localrag.ingest.pacing import JobCancelled, PacedEmbedder, Pacer
from localrag.ingest.scanner import iter_files
from localrag.rag.chunker import Piece, estimate_tokens, split_text, window_lines
from localrag.security import CREDENTIAL_DIRS
from localrag.util import now_iso, sha256_file


def is_builtin_path(path: str) -> bool:
    return path.startswith("localrag://")

PIPELINE_VERSION = 3  # 2: code windows capped by token estimate; 3: loaders, archives, row/OCR metadata
log = logging.getLogger("localrag.pipeline")

SCAN_REPORT_EVERY = 200  # files found between progress updates while scanning


@dataclass
class Stats:
    scanned: int = 0
    indexed: int = 0
    unchanged: int = 0
    skipped: int = 0
    errors: int = 0
    pruned: int = 0


def _load_options(settings: Settings) -> LoadOptions:
    ing = settings.ingest
    return LoadOptions(ocr_enabled=ing.ocr.engine != "none", min_page_chars=ing.ocr.min_page_chars,
                       table_rows=ing.table_rows, max_rows=ing.max_rows_per_table)


def _archive_limits(settings: Settings) -> ArchiveLimits:
    a = settings.ingest.archives
    return ArchiveLimits(max_members=a.max_members, max_total_mb=a.max_total_mb, max_ratio=a.max_ratio,
                         max_member_mb=settings.ingest.max_file_mb)


def build_chunks(segments: list[Segment], cfg: Any) -> list[Piece]:
    out: list[Piece] = []
    for seg in segments:
        if seg.kind == "code":
            base = seg.line_start or 1
            lines = seg.text.splitlines()
            for p in window_lines(lines, cfg.code_lines, cfg.code_overlap):
                first = base + p.line_start - 1
                out.extend(_fit_code(lines[p.line_start - 1:p.line_end], first, cfg))
        elif seg.kind == "table":
            for text in split_text(seg.text, cfg.chunk_tokens, cfg.overlap_tokens):
                out.append(Piece(text=text, row_start=seg.row_start, row_end=seg.row_end,
                                 sheet=seg.sheet, ocr=seg.ocr))
        else:
            for text in split_text(seg.text, cfg.chunk_tokens, cfg.overlap_tokens):
                out.append(Piece(text=text, page=seg.page, ocr=seg.ocr))
    return out


def _fit_code(lines: list[str], first_line: int, cfg: Any) -> list[Piece]:
    """Split a code window until each piece fits chunk_tokens. A single over-long line is split by characters."""
    text = "\n".join(lines)
    tokens = estimate_tokens(text)
    if tokens <= cfg.chunk_tokens:
        return [Piece(text=text, line_start=first_line, line_end=first_line + len(lines) - 1, tokens=tokens)]
    if len(lines) > 1:
        half = len(lines) // 2
        return (_fit_code(lines[:half], first_line, cfg)
                + _fit_code(lines[half:], first_line + half, cfg))
    return [Piece(text=t, line_start=first_line, line_end=first_line)
            for t in split_text(lines[0], cfg.chunk_tokens, cfg.overlap_tokens)]


def _ensure_meta(conn, settings: Settings) -> bool:
    """Record embedding/pipeline identity. On a mismatch every stored document is marked stale (pipeline_version 0),
    so the next index pass re-embeds all of them, even if the job is interrupted part way through."""
    want = {
        "embed_model": settings.embedding.id,
        "embed_dim": str(settings.embedding.dim),
        "pipeline_version": str(PIPELINE_VERSION),
    }
    keys = tuple(want)
    have = {r["key"]: r["value"] for r in conn.execute(
        f"SELECT key, value FROM meta WHERE key IN ({','.join('?' * len(keys))})", keys)}
    force = bool(have) and any(have.get(k) != v for k, v in want.items())
    if force:
        conn.execute("UPDATE documents SET pipeline_version = 0")
    for k, v in want.items():
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (k, v))
    return force


def _write_doc(
    conn, *, source_id: int, uri: str, rel: str, ext: str, loader: str | None,
    size: int | None, mtime_ns: int | None, sha: str | None, status: str, reason: str | None,
    job_id: int, pieces: list[Piece] = (), vectors=(), parent_id: int | None = None,
) -> int:
    """Upsert one document and replace its chunks and vectors in a single transaction. Returns the document id."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT id FROM documents WHERE uri = ?", (uri,)).fetchone()
        values = (source_id, parent_id, rel, ext, loader, size, mtime_ns, sha, status, reason,
                  len(pieces), PIPELINE_VERSION, job_id, now_iso())
        if row:
            doc_id = row["id"]
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute(
                "UPDATE documents SET source_id=?, parent_id=?, rel_path=?, ext=?, loader=?, size=?, "
                "mtime_ns=?, sha256=?, status=?, reason=?, chunk_count=?, pipeline_version=?, last_seen_job=?, "
                "indexed_at=? WHERE id=?",
                (*values, doc_id),
            )
        else:
            cur = conn.execute(
                "INSERT INTO documents(source_id, parent_id, uri, rel_path, ext, loader, size, mtime_ns, sha256, "
                "status, reason, chunk_count, pipeline_version, last_seen_job, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (values[0], values[1], uri, *values[2:]),
            )
            doc_id = cur.lastrowid
        for ord_, (piece, vec) in enumerate(zip(pieces, vectors)):
            cur = conn.execute(
                "INSERT INTO chunks(doc_id, ord, text, token_count, content_hash, page, line_start, line_end, "
                "row_start, row_end, sheet, ocr) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, ord_, piece.text, piece.tokens or estimate_tokens(piece.text),
                 hashlib.sha256(piece.text.encode("utf-8")).hexdigest(),
                 piece.page, piece.line_start, piece.line_end,
                 piece.row_start, piece.row_end, piece.sheet, int(piece.ocr)),
            )
            conn.execute(
                "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, ?)",
                (cur.lastrowid, np.asarray(vec, dtype="<f4").tobytes()),  # = sqlite_vec.serialize_float32
            )
        conn.execute("COMMIT")
        return doc_id
    except Exception:
        conn.execute("ROLLBACK")
        raise


def _index_blob(conn, settings: Settings, source_id: int, uri: str, rel: str, ext: str,
                size: int, mtime_ns: int | None, sha: str, data: bytes, job_id: int, embedder,
                parent_id: int | None = None) -> str:
    """Load, chunk, embed and store one document whose bytes are already in memory."""
    if not supported(ext):
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=size,
                   mtime_ns=mtime_ns, sha=sha, status="skipped", reason="unsupported file type",
                   job_id=job_id, parent_id=parent_id)
        return "skipped"
    try:
        segments, loader = load_segments(rel, data, _load_options(settings))
    except LoadSkip as exc:
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=size,
                   mtime_ns=mtime_ns, sha=sha, status="skipped", reason=exc.reason, job_id=job_id,
                   parent_id=parent_id)
        return "skipped"
    except Exception as exc:  # per-document failure must not fail the job; no document text is logged
        log.warning("load failed for %s: %s", rel, type(exc).__name__)
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=size,
                   mtime_ns=mtime_ns, sha=sha, status="error",
                   reason=f"{type(exc).__name__}: {exc}"[:300], job_id=job_id, parent_id=parent_id)
        return "error"

    pieces = build_chunks(segments, settings.ingest)
    if not pieces:
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=loader, size=size,
                   mtime_ns=mtime_ns, sha=sha, status="skipped", reason="no extractable text",
                   job_id=job_id, parent_id=parent_id)
        return "skipped"
    try:
        vectors = embedder.embed_docs([p.text for p in pieces])
    except JobCancelled:
        raise
    except Exception as exc:
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=loader, size=size,
                   mtime_ns=mtime_ns, sha=sha, status="error",
                   reason=f"embedding failed: {type(exc).__name__}"[:300], job_id=job_id, parent_id=parent_id)
        return "error"
    _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=loader, size=size,
               mtime_ns=mtime_ns, sha=sha, status="indexed", reason=None, job_id=job_id,
               pieces=pieces, vectors=vectors, parent_id=parent_id)
    return "indexed"


def _touch(conn, doc_id: int, job_id: int) -> None:
    """Mark a document and all its archive descendants (nested archives too) as seen, so pruning keeps them."""
    conn.execute(
        "WITH RECURSIVE tree(id) AS (SELECT ? UNION ALL SELECT d.id FROM documents d JOIN tree ON d.parent_id = tree.id) "
        "UPDATE documents SET last_seen_job = ? WHERE id IN (SELECT id FROM tree)", (doc_id, job_id))


def _index_archive(conn, settings: Settings, source_id: int, uri: str, rel: str, ext: str,
                   st, sha: str, data: bytes, job_id: int, embedder, row) -> str:
    # Replace the children from the previous run so removed or changed members are not left behind.
    if row:
        conn.execute("DELETE FROM documents WHERE parent_id = ?", (row["id"],))
    return _expand_archive(conn, settings, source_id, uri, rel, ext, st.st_size, st.st_mtime_ns, sha, data,
                           job_id, embedder, depth=1, parent_id=None)


def _expand_archive(conn, settings: Settings, source_id: int, uri: str, rel: str, ext: str, size: int,
                    mtime_ns: int | None, sha: str, data: bytes, job_id: int, embedder, depth: int,
                    parent_id: int | None) -> str:
    """Write the archive as a document and index its members as children. Nested archives are expanded
    while depth < ingest.archives.max_depth."""
    try:
        members = iter_members(rel, data, _archive_limits(settings))
    except ArchiveRejected as exc:
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=size,
                   mtime_ns=mtime_ns, sha=sha, status="skipped", reason=f"archive rejected: {exc.reason}",
                   job_id=job_id, parent_id=parent_id)
        return "skipped"
    top = parent_id is None
    # A top-level archive row gets its sha/mtime only after every member is stored: if the job stops part way
    # (cancel, crash, shutdown), the next run sees a changed file and expands it again instead of "unchanged".
    archive_id = _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader="archive",
                            size=size, mtime_ns=None if top else mtime_ns, sha=None if top else sha,
                            status="indexed", reason="archive: members indexed separately",
                            job_id=job_id, parent_id=parent_id)
    max_depth = settings.ingest.archives.max_depth
    for name, body in members:
        member_uri, member_rel = f"{uri}!/{name}", f"{rel}!/{name}"
        member_ext = Path(name).suffix.lower()
        if archive_kind(name) is not None:
            if depth + 1 <= max_depth:
                _expand_archive(conn, settings, source_id, member_uri, member_rel, member_ext, len(body),
                                mtime_ns, hashlib.sha256(body).hexdigest(), body, job_id, embedder,
                                depth=depth + 1, parent_id=archive_id)
            continue  # archives deeper than max_depth are not expanded
        if not supported(member_ext):
            continue  # unsupported members get no rows, to keep the index small
        _index_blob(conn, settings, source_id, member_uri, member_rel, member_ext,
                    len(body), mtime_ns, hashlib.sha256(body).hexdigest(), body, job_id, embedder,
                    parent_id=archive_id)
    if top:
        conn.execute("UPDATE documents SET sha256 = ?, mtime_ns = ? WHERE id = ?", (sha, mtime_ns, archive_id))
    return "indexed"


def _unreadable(conn, source_id: int, uri: str, rel: str, ext: str, st, job_id: int, exc: OSError) -> str:
    """One unreadable file is recorded as an error document; it must not fail the whole job."""
    _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=st.st_size,
               mtime_ns=st.st_mtime_ns, sha=None, status="error", reason=f"read failed: {exc}"[:300],
               job_id=job_id)
    return "error"


def _index_file(conn, settings: Settings, src, root: Path, path: Path, job_id: int, embedder, force: bool) -> str:
    uri = str(path.resolve())
    is_file_source = src["kind"] == "file"
    rel = path.name if is_file_source else path.relative_to(root).as_posix()
    ext = path.suffix.lower()
    source_id = src["id"]
    is_archive = archive_kind(rel) is not None
    try:
        st = path.stat()
    except OSError as exc:
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=None,
                   mtime_ns=None, sha=None, status="error", reason=f"stat failed: {exc}"[:300],
                   job_id=job_id)
        return "error"

    row = conn.execute(
        "SELECT id, status, reason, size, mtime_ns, sha256, pipeline_version FROM documents WHERE uri = ?", (uri,)
    ).fetchone()
    same_stat = bool(row) and row["size"] == st.st_size and row["mtime_ns"] == st.st_mtime_ns
    current = bool(row) and row["pipeline_version"] == PIPELINE_VERSION and not force

    # Unsupported types are rejected before hashing, so they cost nothing on every reindex.
    if not is_archive and not supported(ext):
        if same_stat and current and row["status"] == "skipped" and row["reason"] == "unsupported file type":
            _touch(conn, row["id"], job_id)
            return "unchanged"
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=st.st_size,
                   mtime_ns=st.st_mtime_ns, sha=None, status="skipped", reason="unsupported file type",
                   job_id=job_id)
        return "skipped"

    # Only documents indexed successfully are skipped as unchanged. Skipped or failed documents are
    # retried, so a new loader or OCR can pick them up without a manual reset.
    if same_stat and current and row["status"] == "indexed":
        _touch(conn, row["id"], job_id)
        return "unchanged"

    max_bytes = settings.ingest.max_file_mb * 1024 * 1024
    if st.st_size > max_bytes:
        _write_doc(conn, source_id=source_id, uri=uri, rel=rel, ext=ext, loader=None, size=st.st_size,
                   mtime_ns=st.st_mtime_ns, sha=None, status="skipped",
                   reason=f"larger than {settings.ingest.max_file_mb} MB", job_id=job_id)
        return "skipped"

    try:
        sha = sha256_file(path)
    except OSError as exc:
        return _unreadable(conn, source_id, uri, rel, ext, st, job_id, exc)
    if (row and not force and row["sha256"] == sha and row["pipeline_version"] == PIPELINE_VERSION
            and row["status"] == "indexed"):
        conn.execute("UPDATE documents SET size=?, mtime_ns=? WHERE id=?",
                     (st.st_size, st.st_mtime_ns, row["id"]))
        _touch(conn, row["id"], job_id)
        return "unchanged"

    try:
        data = path.read_bytes()
    except OSError as exc:
        return _unreadable(conn, source_id, uri, rel, ext, st, job_id, exc)
    if is_archive:
        return _index_archive(conn, settings, source_id, uri, rel, ext, st, sha, data, job_id, embedder, row)
    return _index_blob(conn, settings, source_id, uri, rel, ext, st.st_size, st.st_mtime_ns, sha, data,
                       job_id, embedder)


def index_source(
    settings: Settings,
    source_id: int,
    embedder,
    job_id: int,
    cancel: threading.Event | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    pacer: Pacer | None = None,
) -> dict[str, Any]:
    """Index one source. `pacer` limits the job's duty cycle and handles pause and cancel; without one the
    job runs at full speed and only honours `cancel`."""
    pacer = pacer or Pacer(duty=1.0, cancel=cancel)
    try:
        return _index_source(settings, source_id, embedder, job_id, pacer, progress or (lambda p: None))
    except BaseException:
        # Cancelled, failed or interrupted: never leave the source stuck in 'indexing'.
        conn = db.connect(settings.db_path)
        conn.execute(
            "UPDATE sources SET state = CASE WHEN last_indexed_at IS NULL THEN 'new' ELSE 'ready' END "
            "WHERE id = ? AND state = 'indexing'",
            (source_id,),
        )
        raise


def _scan(settings: Settings, src, root: Path, pacer: Pacer,
          progress: Callable[[dict[str, Any]], None], walk_errors: list[str]) -> list[Path]:
    """List the source's files, smallest first. Small files finish fast, so progress moves early, and if the
    job is cancelled or interrupted most files are already indexed; a re-run skips them cheaply."""
    if src["kind"] == "file":
        return [root]
    found: list[Path] = []
    for path in iter_files(
        root,
        respect_gitignore=settings.ingest.respect_gitignore,
        excludes=json.loads(src["exclude_json"] or "[]"),
        includes=json.loads(src["include_json"] or "[]"),
        # Same folders add_source refuses as a source; a parent folder (e.g. ~) must not reach them either.
        skip_roots=[settings.data_dir, *(Path(d).expanduser() for d in CREDENTIAL_DIRS)],
        errors=walk_errors,
    ):
        found.append(path)
        if len(found) % SCAN_REPORT_EVERY == 0:
            pacer.check()
            progress({"phase": "scanning", "done": 0, "total": 0, "found": len(found), "current": path.name})
    return sorted(found, key=_size)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _index_source(
    settings: Settings,
    source_id: int,
    embedder,
    job_id: int,
    pacer: Pacer,
    progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    conn = db.connect(settings.db_path)
    src = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    if src is None:
        return {"status": "missing"}
    root = Path(src["path"])
    force = _ensure_meta(conn, settings)
    if is_builtin_path(src["path"]):
        from localrag import corrections

        return corrections.sync(settings, embedder)
    if force:
        # The built-in corrections source is not part of a default index run, so re-embed it here too.
        from localrag import corrections

        corrections.sync(settings, embedder)

    if not root.exists() or not os.access(root, os.R_OK):
        conn.execute("UPDATE sources SET state='unavailable' WHERE id=?", (source_id,))
        return {"status": "unavailable", **asdict(Stats())}

    conn.execute("UPDATE sources SET state='indexing' WHERE id=?", (source_id,))
    progress({"phase": "scanning", "done": 0, "total": 0, "found": 0, "current": root.name})
    walk_errors: list[str] = []
    files = _scan(settings, src, root, pacer, progress, walk_errors)
    paced = PacedEmbedder(embedder, pacer, getattr(embedder, "batch_size", 8))

    stats = Stats()
    total = len(files)
    for i, path in enumerate(files):
        pacer.check()
        # Report before the file so `current` is the file being worked on, not the one just finished.
        progress({"phase": "indexing", "done": i, "total": total, "current": path.name, **_counts(stats)})
        outcome = _index_file(conn, settings, src, root, path, job_id, paced, force)
        stats.scanned += 1
        field = outcome if outcome in ("indexed", "unchanged", "skipped") else "errors"
        setattr(stats, field, getattr(stats, field) + 1)
        pacer.tick()
    progress({"phase": "pruning", "done": total, "total": total, "current": "", **_counts(stats)})
    pacer.check()

    if walk_errors:
        # Pruning needs a complete scan (module docstring); keep documents under folders we could not read.
        log.warning("source %s: %d folder(s) could not be read; skipping prune", source_id, len(walk_errors))
        stats.pruned = 0
    else:
        stats.pruned = conn.execute(
            "DELETE FROM documents WHERE source_id = ? AND (last_seen_job IS NULL OR last_seen_job != ?)",
            (source_id, job_id),
        ).rowcount
    conn.execute("UPDATE sources SET state='ready', last_indexed_at=? WHERE id=?", (now_iso(), source_id))
    return {"status": "ready", **asdict(stats)}


def _counts(stats: Stats) -> dict[str, int]:
    return {"indexed": stats.indexed, "unchanged": stats.unchanged, "skipped": stats.skipped,
            "errors": stats.errors}


def write_text_document(settings: Settings, source_id: int, uri: str, name: str, text: str, embedder) -> str:
    """Index a text document that is not a file on disk (knowledge corrections). job_id 0 is never pruned.
    `name` is the display name shown in citations; it must end in .txt so the text loader is chosen."""
    conn = db.connect(settings.db_path)
    data = text.encode("utf-8")
    return _index_blob(conn, settings, source_id, uri, name, ".txt", len(data), None,
                       hashlib.sha256(data).hexdigest(), data, 0, embedder)


def delete_text_document(conn, uri: str) -> None:
    conn.execute("DELETE FROM documents WHERE uri = ?", (uri,))
