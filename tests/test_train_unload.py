import threading

import pytest

from localrag import db
from localrag.train import recipe
from localrag.train.manager import TrainManager


@pytest.mark.parametrize("model_id, mode, expected", [
    ("mlx-community/Qwen2.5-7B-Instruct-4bit", "auto", True),
    ("mlx-community/Qwen2.5-3B-Instruct-4bit", "auto", False),
    ("mlx-community/Qwen2.5-1.5B-Instruct-4bit", "auto", False),
    ("mlx-community/Llama-3.2-3B-Instruct-4bit", "auto", False),
    ("mlx-community/Llama-3.1-8B-Instruct-4bit", "auto", True),
    ("mlx-community/some-model-without-size", "auto", False),
    ("mlx-community/Qwen2.5-3B-Instruct-4bit", "always", True),
    ("mlx-community/Qwen2.5-7B-Instruct-4bit", "never", False),
    ("mlx-community/Qwen2.5-7B-Instruct-4bit", " Yes ", True),
    ("mlx-community/Qwen2.5-7B-Instruct-4bit", "off", False),
])
def test_should_unload(settings, model_id, mode, expected):
    settings.model.id = model_id
    settings.model.unload_during_training = mode
    assert recipe.should_unload(settings) is expected


def _insert_training_job(settings, tmp_path):
    conn = db.connect(settings.db_path)
    cur = conn.execute("INSERT INTO jobs(kind, status, created_at) VALUES ('train', 'running', 'now')")
    job_id = cur.lastrowid
    conn.execute(
        "INSERT INTO adapters(version, base_model, path, status, job_id, created_at) "
        "VALUES ('v001', ?, ?, 'training', ?, 'now')",
        (settings.model.id, str(tmp_path / "v001"), job_id),
    )
    return job_id


def _manager_on_fast_path(settings, monkeypatch):
    heavy = threading.Lock()
    heavy.acquire()  # start() takes the heavy-job slot before _run; _run releases it
    mgr = TrainManager(settings, heavy)
    monkeypatch.setattr(mgr, "tokenizer", lambda: None)
    monkeypatch.setattr(mgr, "_self_anchors", lambda plan, adir: [])
    return mgr, heavy


def test_hooks_bracket_the_job_and_slot_is_released_after_after_hook(settings, tmp_path, monkeypatch):
    job_id = _insert_training_job(settings, tmp_path)
    mgr, heavy = _manager_on_fast_path(settings, monkeypatch)
    calls = []

    def before():
        calls.append("before")
        mgr._cancel.set()  # stop the job right after the hook: the fast path ends as cancelled
        return True

    def after(unloaded):
        calls.append(("after", unloaded, heavy.locked()))  # the slot is still held when the hook runs

    mgr.set_engine_hooks(before, after)
    mgr._run(job_id, "v001", tmp_path / "v001")

    assert calls == ["before", ("after", True, True)]
    assert heavy.acquire(blocking=False) is True, "heavy slot was not released"
    heavy.release()


def test_failing_hooks_are_logged_and_never_raised(settings, tmp_path, monkeypatch):
    job_id = _insert_training_job(settings, tmp_path)
    mgr, heavy = _manager_on_fast_path(settings, monkeypatch)
    calls = []

    def before():
        calls.append("before")
        mgr._cancel.set()
        raise RuntimeError("unload failed")

    def after(unloaded):
        calls.append(("after", unloaded))
        raise RuntimeError("reload failed")

    mgr.set_engine_hooks(before, after)
    mgr._run(job_id, "v001", tmp_path / "v001")

    assert calls == ["before", ("after", False)]
    assert heavy.acquire(blocking=False) is True
    heavy.release()


def test_app_hooks_unload_engine_for_training_and_reload_active_adapter(client, settings, tmp_path):
    settings.model.unload_during_training = "always"
    conn = db.connect(settings.db_path)
    conn.execute(
        "INSERT INTO adapters(version, base_model, path, status, is_active, created_at) "
        "VALUES ('v001', ?, ?, 'ready', 1, 'now')", (settings.model.id, str(tmp_path / "v001")))
    engine = client.app.state.engine
    mgr = client.app.state.train

    def in_thread(fn):
        # The hooks block on the server loop, which the TestClient portal runs on its own thread.
        t = threading.Thread(target=fn)
        t.start()
        t.join(timeout=30)
        assert not t.is_alive(), "hook did not return"

    in_thread(lambda: mgr._before_hook())
    assert engine.state.state == "unloaded"

    in_thread(lambda: mgr._after_hook(True))
    assert engine.state.state == "ready"
    assert engine.state.adapter == "v001"


def test_app_hooks_leave_engine_alone_when_unload_is_off(client, settings):
    settings.model.unload_during_training = "never"
    mgr = client.app.state.train
    assert mgr._before_hook() is False
    assert client.app.state.engine.state.state == "ready"
