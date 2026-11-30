import os

import pytest

from localrag import db
from localrag.ingest.pipeline import index_source
from localrag.rag.embedder import HashEmbedder


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read chmod 000 files")
def test_unreadable_file_is_an_error_document_not_a_failed_job(settings, docs_dir, job_id):
    good = docs_dir / "good.txt"
    good.write_text("The refund window is thirty days from purchase date.", encoding="utf-8")
    locked = docs_dir / "locked.txt"
    locked.write_text("This file cannot be read.", encoding="utf-8")
    locked.chmod(0)
    try:
        conn = db.connect(settings.db_path)
        cur = conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                           (str(docs_dir.resolve()),))
        sid = cur.lastrowid
        summary = index_source(settings, sid, HashEmbedder(384), job_id)
        assert summary["status"] == "ready", summary
        rows = {r["rel_path"]: r for r in conn.execute("SELECT rel_path, status, reason FROM documents").fetchall()}
        assert rows["good.txt"]["status"] == "indexed"
        assert rows["locked.txt"]["status"] == "error"
        assert "read failed" in rows["locked.txt"]["reason"]
    finally:
        locked.chmod(0o600)
