import threading
from pathlib import Path

import pytest

from localrag import db
from localrag.train import dataset
from localrag.train.manager import TrainManager


def test_cancel_during_anchors_does_not_start_training(settings, tmp_path, monkeypatch):
    conn = db.connect(settings.db_path)
    cur = conn.execute("INSERT INTO jobs(kind, status, created_at) VALUES ('train', 'running', 'now')")
    job_id = cur.lastrowid
    conn.execute(
        "INSERT INTO adapters(version, base_model, path, status, job_id, created_at) "
        "VALUES ('v001', ?, ?, 'training', ?, 'now')",
        (settings.model.id, str(tmp_path / "v001"), job_id),
    )

    heavy = threading.Lock()
    heavy.acquire()  # start() takes the heavy-job slot before _run; _run releases it
    mgr = TrainManager(settings, heavy)
    monkeypatch.setattr(mgr, "tokenizer", lambda: None)

    def cancel_during_anchors(plan, adir):
        mgr._cancel.set()  # user pressed Cancel while base-model anchors were being generated
        return []

    monkeypatch.setattr(mgr, "_self_anchors", cancel_during_anchors)

    built = []
    monkeypatch.setattr(dataset, "build", lambda *a, **k: built.append(True))  # must not run after cancel

    mgr._run(job_id, "v001", tmp_path / "v001")

    assert built == [], "training data was built after cancel"
    row = conn.execute("SELECT status FROM adapters WHERE version = 'v001'").fetchone()
    assert row["status"] == "cancelled"
    job = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
    assert job["status"] == "cancelled"
