"""Background indexing: duty cycle, pause/resume, yielding to chat, QoS isolation, progress, batching."""
import asyncio
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from localrag import db
from localrag.api.app import create_app
from localrag.ingest.pacing import QOS_CLASSES, JobCancelled, PacedEmbedder, Pacer, set_thread_qos, thread_qos
from localrag.ingest.pipeline import index_source
from localrag.llm.engine import FakeEngine
from localrag.rag.embedder import HashEmbedder, MlxEmbedder
from tests.conftest import HEADERS, TOKEN


class SlowEmbedder(HashEmbedder):
    batch_size = 2

    def __init__(self, delay: float):
        super().__init__(384)
        self.delay = delay
        self.calls = 0

    def embed_docs(self, texts):
        self.calls += 1
        time.sleep(self.delay)
        return super().embed_docs(texts)


def _add_source(settings, path):
    conn = db.connect(settings.db_path)
    return conn.execute("INSERT INTO sources(path, kind, include_json, exclude_json, created_at) "
                        "VALUES (?, 'dir', '[]', '[]', 'now')", (str(path.resolve()),)).lastrowid


def _write_files(root, sizes):
    for i, n in enumerate(sizes):
        (root / f"f{i}.txt").write_text(" ".join(f"w{i}x{j}" for j in range(n)))


def test_pacer_holds_duty_cycle():
    pacer = Pacer(duty=0.5)
    time.sleep(0.1)          # "work"
    t = time.monotonic()
    pacer.tick()
    assert 0.08 <= time.monotonic() - t <= 0.3
    full = Pacer(duty=1.0)
    time.sleep(0.05)
    t = time.monotonic()
    full.tick()
    assert time.monotonic() - t < 0.02


def test_pacer_pause_resume_and_cancel_while_paused():
    pacer = Pacer(duty=1.0)
    pacer.pause()
    done = threading.Event()
    threading.Thread(target=lambda: (pacer.tick(), done.set()), daemon=True).start()
    time.sleep(0.4)
    assert not done.is_set() and pacer.state == "paused"
    pacer.resume()
    assert done.wait(1.0)

    cancel = threading.Event()
    paused = Pacer(duty=1.0, cancel=cancel)
    paused.pause()
    errors = []

    def run():
        try:
            paused.tick()
        except JobCancelled as exc:
            errors.append(exc)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.1)
    t = time.monotonic()
    cancel.set()
    th.join(1.0)
    assert errors and time.monotonic() - t < 0.5


def test_pacer_waits_while_chat_generates():
    busy = threading.Event()
    busy.set()
    pacer = Pacer(duty=1.0, yield_to=busy.is_set)
    done = threading.Event()
    threading.Thread(target=lambda: (pacer.tick(), done.set()), daemon=True).start()
    time.sleep(0.3)
    assert not done.is_set() and pacer.state == "waiting_for_chat"
    busy.clear()
    assert done.wait(1.0)


def test_paced_embedder_ticks_per_group_and_keeps_order():
    inner = HashEmbedder(384)
    ticks = []
    pacer = Pacer(duty=1.0)
    pacer.tick = lambda: ticks.append(1)
    texts = ["a b c d e f", "a", "a b c", "x y", "q"]
    out = PacedEmbedder(inner, pacer, group=2).embed_docs(texts)
    assert len(ticks) == 3
    assert (out == inner.embed_docs(texts)).all()


def test_cancel_inside_a_large_file(settings, docs_dir, job_id):
    (docs_dir / "big.txt").write_text(" ".join(f"word{i}" for i in range(40000)))
    sid = _add_source(settings, docs_dir)
    emb = SlowEmbedder(0.05)
    cancel = threading.Event()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    t = time.monotonic()
    with pytest.raises(JobCancelled):
        index_source(settings, sid, emb, job_id, cancel)
    assert time.monotonic() - t < 1.5
    doc = db.connect(settings.db_path).execute("SELECT status FROM documents").fetchone()
    assert doc is None   # the half-embedded document was not written as an error


def test_progress_is_accurate_and_smallest_first(settings, docs_dir, job_id):
    _write_files(docs_dir, [3000, 10, 500])
    sid = _add_source(settings, docs_dir)
    seen = []
    index_source(settings, sid, HashEmbedder(384), job_id, progress=seen.append)
    phases = [p["phase"] for p in seen]
    assert phases[0] == "scanning" and phases[-1] == "pruning"
    indexing = [p for p in seen if p["phase"] == "indexing"]
    assert [p["done"] for p in indexing] == [0, 1, 2] and all(p["total"] == 3 for p in indexing)
    assert [p["current"] for p in indexing] == ["f1.txt", "f2.txt", "f0.txt"]
    assert seen[-1]["done"] == 3 and seen[-1]["indexed"] == 3


def test_mlx_batches_cap_padded_tokens():
    emb = MlxEmbedder("unused", 384, batch_size=8, query_prefix="", batch_tokens=1000)
    batches = emb._batches([400, 100, 300, 50, 120, 600])
    # shortest first; each batch: count x longest <= 1000 or a single text
    assert batches == [[3, 1, 4], [2, 0], [5]]
    assert MlxEmbedder("unused", 384, batch_size=4, query_prefix="")._batches([5] * 6) == [[0, 1, 2, 3], [4, 5]]


@pytest.mark.skipif(sys.platform != "darwin", reason="thread QoS is macOS only")
def test_index_thread_qos_does_not_leak_to_chat_threads(settings):
    settings.ingest.index_qos = "utility"
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=HashEmbedder(384), load_model=False)
    try:
        assert app.state.index_executor.submit(thread_qos).result() == QOS_CLASSES["utility"]
        assert asyncio.run(asyncio.to_thread(thread_qos)) not in QOS_CLASSES.values()
    finally:
        app.state.index_executor.shutdown()
    assert set_thread_qos("default") is False   # 'default' leaves the thread as it is


def test_pause_resume_endpoints(settings, docs_dir):
    _write_files(docs_dir, [200] * 8)
    app = create_app(settings, TOKEN, engine=FakeEngine(), embedder=SlowEmbedder(0.1), load_model=False)
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.server.port}") as c:
        assert c.post("/api/jobs/999/pause", headers=HEADERS).status_code == 404
        job = c.post("/api/sources", json={"path": str(docs_dir)}, headers=HEADERS).json()["job_id"]
        assert c.post(f"/api/jobs/{job}/pause", headers=HEADERS).status_code == 202
        time.sleep(0.6)
        live = c.get(f"/api/jobs/{job}", headers=HEADERS).json()["live_progress"]
        assert live["state"] == "paused"
        done_before = live["done"]
        time.sleep(0.5)
        assert c.get(f"/api/jobs/{job}", headers=HEADERS).json()["live_progress"]["done"] == done_before
        assert c.post(f"/api/jobs/{job}/resume", headers=HEADERS).status_code == 202
        for _ in range(100):
            row = c.get(f"/api/jobs/{job}", headers=HEADERS).json()
            if row["status"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert row["status"] == "succeeded"
