import hashlib
import os
import threading
import zipfile

import pymupdf
import pytest

from localrag import db
from localrag.config import Settings
from localrag.ingest.pipeline import PIPELINE_VERSION, JobCancelled, index_source
from localrag.rag.embedder import HashEmbedder
from localrag.rag.retriever import search



def _make_docs(root):
    (root / "notes.md").write_text("# Policy\n\nOur refund policy allows returns within 30 days.", encoding="utf-8")
    (root / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (root / "blob.txt").write_bytes(b"\x00\x01\x02binary")
    (root / "image.bin").write_bytes(b"\x89PNG")
    (root / ".gitignore").write_text("secret.txt\n", encoding="utf-8")
    (root / "secret.txt").write_text("do not index", encoding="utf-8")
    (root / ".env").write_text("TOKEN=1", encoding="utf-8")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Warranty covers two years of manufacturing defects.")
    doc.save(str(root / "manual.pdf"))
    doc.close()


def _add_source(settings, root):
    conn = db.connect(settings.db_path)
    cur = conn.execute(
        "INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')", (str(root.resolve()),)
    )
    return cur.lastrowid


def _run(settings, sid, job_id, cancel=None):
    return index_source(settings, sid, HashEmbedder(384), job_id, cancel)


def _docs(settings):
    conn = db.connect(settings.db_path)
    return {r["rel_path"]: (r["status"], r["reason"]) for r in conn.execute("SELECT * FROM documents")}


def _stored_sha256(settings, rel_path):
    conn = db.connect(settings.db_path)
    row = conn.execute("SELECT sha256 FROM documents WHERE rel_path = ?", (rel_path,)).fetchone()
    return row["sha256"] if row else None


def test_first_index_indexes_supported_files_only(settings, docs_dir, job_id):
    _make_docs(docs_dir)
    sid = _add_source(settings, docs_dir)
    stats = _run(settings, sid, job_id)
    docs = _docs(settings)
    assert docs["notes.md"][0] == "indexed"
    assert docs["app.py"][0] == "indexed"
    assert docs["manual.pdf"][0] == "indexed"
    assert docs["blob.txt"] == ("skipped", "binary file")
    assert docs["image.bin"] == ("skipped", "unsupported file type")
    assert "secret.txt" not in docs  # honoured .gitignore
    assert ".env" not in docs        # hidden files skipped
    assert stats["indexed"] == 3 and stats["pruned"] == 0


def test_second_run_is_incremental(settings, docs_dir, job_id):
    _make_docs(docs_dir)
    sid = _add_source(settings, docs_dir)
    _run(settings, sid, job_id)
    stats = _run(settings, sid, job_id)
    assert stats["indexed"] == 0
    assert stats["unchanged"] >= 4


def test_changed_file_is_reindexed_and_removed_file_pruned(settings, docs_dir, job_id):
    _make_docs(docs_dir)
    sid = _add_source(settings, docs_dir)
    _run(settings, sid, job_id)
    (docs_dir / "notes.md").write_text("# Policy\n\nRefunds now allowed for 60 days.", encoding="utf-8")
    (docs_dir / "app.py").unlink()
    job2 = db.connect(settings.db_path).execute(
        "INSERT INTO jobs(kind, status, created_at) VALUES ('index', 'running', 'now')").lastrowid
    stats = _run(settings, sid, job2)
    assert stats["indexed"] == 1
    assert stats["pruned"] == 1
    assert "app.py" not in _docs(settings)


def test_unavailable_root_deletes_nothing(settings, tmp_path_factory, job_id):
    root = tmp_path_factory.mktemp("gone")
    _make_docs(root)
    sid = _add_source(settings, root)
    _run(settings, sid, job_id)
    before = _docs(settings)
    for child in root.iterdir():
        child.unlink() if child.is_file() else None
    root.rmdir()
    stats = _run(settings, sid, job_id)
    assert stats["status"] == "unavailable"
    assert _docs(settings) == before
    state = db.connect(settings.db_path).execute("SELECT state FROM sources WHERE id=?", (sid,)).fetchone()[0]
    assert state == "unavailable"


def test_cancel_raises_and_does_not_prune(settings, docs_dir, job_id):
    import threading

    _make_docs(docs_dir)
    sid = _add_source(settings, docs_dir)
    _run(settings, sid, job_id)
    cancel = threading.Event()
    cancel.set()
    try:
        _run(settings, sid, job_id, cancel)
        raise AssertionError("expected JobCancelled")
    except JobCancelled:
        pass
    assert "notes.md" in _docs(settings)


def test_keyword_and_vector_retrieval_finds_policy(settings, docs_dir, job_id):
    _make_docs(docs_dir)
    sid = _add_source(settings, docs_dir)
    _run(settings, sid, job_id)
    conn = db.connect(settings.db_path)
    emb = HashEmbedder(384)
    hits = search(conn, emb.embed_query("refund policy returns"), "refund policy returns",
                  top_k=3, candidate_k=10, rrf_k=60)
    assert hits and hits[0].rel_path == "notes.md"
    assert hits[0].label.startswith("notes.md")


def test_fk_cascade_clears_vectors_and_fts(settings, docs_dir, job_id):
    _make_docs(docs_dir)
    sid = _add_source(settings, docs_dir)
    _run(settings, sid, job_id)
    conn = db.connect(settings.db_path)
    conn.execute("DELETE FROM sources WHERE id=?", (sid,))
    assert conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'refund'").fetchone()[0] == 0


def test_skipped_document_is_retried_when_stat_is_unchanged(settings, docs_dir, job_id):
    # A document recorded as skipped (e.g. before a loader existed) must be re-evaluated on reindex.
    (docs_dir / "later.md").write_text("content a new loader can now read", encoding="utf-8")
    sid = _add_source(settings, docs_dir)
    st = (docs_dir / "later.md").stat()
    conn = db.connect(settings.db_path)
    conn.execute(
        "INSERT INTO documents(source_id, uri, rel_path, ext, size, mtime_ns, status, reason, chunk_count, "
        "pipeline_version, last_seen_job) VALUES (?, ?, 'later.md', '.md', ?, ?, 'skipped', 'no text layer', 0, ?, 0)",
        (sid, str((docs_dir / "later.md").resolve()), st.st_size, st.st_mtime_ns, PIPELINE_VERSION),
    )
    stats = _run(settings, sid, job_id)
    assert stats["indexed"] == 1
    assert _docs(settings)["later.md"] == ("indexed", None)


def test_unsupported_binary_is_not_hashed(settings, docs_dir, job_id, monkeypatch):
    import localrag.ingest.pipeline as pl

    (docs_dir / "model.bin").write_bytes(b"\x00\x01\x02")
    sid = _add_source(settings, docs_dir)
    monkeypatch.setattr(pl, "sha256_file", lambda p: (_ for _ in ()).throw(AssertionError("hashed")))
    stats = _run(settings, sid, job_id)
    assert stats["skipped"] == 1
    assert _docs(settings)["model.bin"] == ("skipped", "unsupported file type")


def test_source_filter_ranks_within_source_not_after_global_top_k(settings, tmp_path_factory, job_id):
    big = tmp_path_factory.mktemp("big")
    small = tmp_path_factory.mktemp("small")
    for i in range(40):
        (big / f"doc{i}.txt").write_text(f"refund policy returns variant {i} shipping warehouse number {i}", encoding="utf-8")
    (small / "only.txt").write_text("Gift cards never expire and can be used at any store.", encoding="utf-8")
    sid_big = _add_source(settings, big)
    sid_small = _add_source(settings, small)
    _run(settings, sid_big, job_id)
    _run(settings, sid_small, job_id)
    conn = db.connect(settings.db_path)
    emb = HashEmbedder(384)
    q = "refund policy returns"
    unfiltered = search(conn, emb.embed_query(q), q, top_k=3, candidate_k=5, rrf_k=60)
    assert all(h.source_id == sid_big for h in unfiltered)
    # The query is closest to the big source. The old post-filter returned nothing here (empty global top-2).
    q2 = "refund policy returns warehouse number"
    filtered = search(conn, emb.embed_query(q2), q2, top_k=3,
                      candidate_k=2, rrf_k=60, source_ids=[sid_small])
    assert filtered and all(h.source_id == sid_small for h in filtered)


def test_prompt_budget_uses_supplied_tokenizer_count():
    from localrag.llm.prompts import pack_sources
    from localrag.rag.retriever import Hit

    hit = lambda i: Hit(chunk_id=i, doc_id=1, source_id=1, uri="u", rel_path="a.md", text="x" * 40,
                        page=None, line_start=None, line_end=None, score=1.0)
    hits = [hit(i) for i in range(5)]
    estimate = pack_sources(hits, 45)
    strict = pack_sources(hits, 45, count=lambda t: len(t) // 2)  # a tokenizer that counts more per char
    assert len(strict) < len(estimate)


def _new_job(settings):
    return db.connect(settings.db_path).execute(
        "INSERT INTO jobs(kind, status, created_at) VALUES ('index','running','now')").lastrowid


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, body in members.items():
            z.writestr(name, body)


class TripEmbedder(HashEmbedder):
    """Sets the cancel event after the Nth embed call returns (simulates cancel mid-archive)."""

    def __init__(self, cancel, trip_at):
        super().__init__(384)
        self.cancel, self.trip_at, self.n = cancel, trip_at, 0

    def embed_docs(self, texts):
        out = super().embed_docs(texts)
        self.n += 1
        if self.n == self.trip_at:
            self.cancel.set()
        return out


def test_archive_cancelled_midway_is_reexpanded_on_next_run(settings, docs_dir):
    sid = _add_source(settings, docs_dir)
    _zip(docs_dir / "pack.zip", {"a.md": "alpha policy text", "b.md": "bravo policy text",
                                 "c.md": "charlie policy text"})
    index_source(settings, sid, HashEmbedder(384), _new_job(settings))
    _zip(docs_dir / "pack.zip", {"a.md": "alpha policy changed", "b.md": "bravo policy text",
                                 "c.md": "charlie policy text"})
    cancel = threading.Event()
    with pytest.raises(JobCancelled):
        index_source(settings, sid, TripEmbedder(cancel, trip_at=2), _new_job(settings), cancel)
    index_source(settings, sid, HashEmbedder(384), _new_job(settings))
    assert {"pack.zip!/a.md", "pack.zip!/b.md", "pack.zip!/c.md"} <= _docs(settings).keys()
    assert _stored_sha256(settings, "pack.zip!/a.md") == hashlib.sha256(b"alpha policy changed").hexdigest()
    stats = index_source(settings, sid, HashEmbedder(384), _new_job(settings))
    assert stats["unchanged"] >= 1


def test_unreadable_subfolder_documents_survive_rerun(settings, docs_dir):
    if os.geteuid() == 0:
        pytest.skip("root can read chmod 000 folders")
    sid = _add_source(settings, docs_dir)
    (docs_dir / "sub").mkdir()
    (docs_dir / "sub" / "x.md").write_text("hidden text about refunds", encoding="utf-8")
    (docs_dir / "top.md").write_text("top level text", encoding="utf-8")
    index_source(settings, sid, HashEmbedder(384), _new_job(settings))
    assert "sub/x.md" in _docs(settings)
    os.chmod(docs_dir / "sub", 0)
    try:
        stats = index_source(settings, sid, HashEmbedder(384), _new_job(settings))
    finally:
        os.chmod(docs_dir / "sub", 0o755)
    assert "sub/x.md" in _docs(settings)
    assert stats["pruned"] == 0


def test_corrupt_archive_does_not_stop_the_job(settings, docs_dir, job_id):
    import io as _io

    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("good.md", "good member text")
        z.writestr("bad.md", "hello world payload")
    (docs_dir / "pack.zip").write_bytes(buf.getvalue().replace(b"hello world payload", b"jello world payload"))
    (docs_dir / "notes.md").write_text("# Notes\n\nsome notes", encoding="utf-8")
    sid = _add_source(settings, docs_dir)
    _run(settings, sid, job_id)
    docs = _docs(settings)
    assert docs["notes.md"][0] == "indexed"
    assert docs["pack.zip!/good.md"][0] == "indexed"
