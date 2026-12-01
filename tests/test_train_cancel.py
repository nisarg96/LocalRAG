import threading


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


def test_cancel_before_worker_start_never_launches_it(settings, tmp_path, monkeypatch):
    from localrag.train import manager as manager_mod

    mgr = TrainManager(settings, threading.Lock())
    launched = []

    def fake_popen(*a, **k):
        launched.append(a)
        raise AssertionError("worker started")

    monkeypatch.setattr(manager_mod.subprocess, "Popen", fake_popen)
    mgr._cancel.set()
    rc = mgr._run_worker(tmp_path / "lora.yaml", tmp_path / "train.log")
    assert launched == []
    assert rc != 0


def test_heavy_slot_released_when_usage_record_fails(settings, tmp_path, monkeypatch):
    import sqlite3

    from localrag import usage

    conn = db.connect(settings.db_path)
    cur = conn.execute("INSERT INTO jobs(kind, status, created_at) VALUES ('train', 'running', 'now')")
    job_id = cur.lastrowid
    conn.execute(
        "INSERT INTO adapters(version, base_model, path, status, job_id, created_at) "
        "VALUES ('v001', ?, ?, 'training', ?, 'now')",
        (settings.model.id, str(tmp_path / "v001"), job_id),
    )
    heavy = threading.Lock()
    heavy.acquire()
    mgr = TrainManager(settings, heavy)

    def no_tokenizer():
        raise RuntimeError("no tokenizer")

    def locked_record(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(mgr, "tokenizer", no_tokenizer)
    monkeypatch.setattr(usage, "record", locked_record)
    mgr._run(job_id, "v001", tmp_path / "v001")
    assert heavy.acquire(blocking=False) is True
    heavy.release()
    job = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
    assert job["status"] == "failed"
