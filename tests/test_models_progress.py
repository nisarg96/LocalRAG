import pathlib
import subprocess
import sys
import threading
from dataclasses import dataclass

import pytest

from localrag import models_progress as mp
from localrag.config import EmbeddingCfg, Settings
from localrag.models_progress import InvalidTransition, ProgressTracker, prefetch, tqdm_class_for

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ROOT = pathlib.Path(__file__).resolve().parent.parent
SNAPSHOT_KEYS = {
    "state", "message", "model_id", "offline", "current_repo", "current_file", "bytes_done", "bytes_total",
    "percent", "files_done", "files_total", "files", "error", "started_at", "updated_at",
}


def _drive(t: ProgressTracker, target: str) -> None:
    """Walk a fresh tracker along the happy path until it is in `target`."""
    if target == "idle":
        return
    path = ["queued", "downloading", "verifying", "loading", "ready"]
    t.begin(MODEL, offline=False)
    for state in path[1: path.index(target) + 1] if target != "queued" else []:
        t.set_state(state)


def test_initial_snapshot_is_idle():
    snap = ProgressTracker(clock=lambda: 5.0).snapshot()
    assert snap.state == "idle"
    assert snap.percent is None
    assert snap.files == ()
    assert set(snap.to_dict()) == SNAPSHOT_KEYS


def test_happy_path_transitions():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    t.set_state("downloading")
    t.set_state("verifying")
    t.set_state("loading")
    t.set_state("ready")
    snap = t.snapshot()
    assert snap.state == "ready"
    assert snap.percent == 100.0


def test_invalid_transition_raises():
    t = ProgressTracker()
    with pytest.raises(InvalidTransition):
        t.set_state("ready")
    t.set_state("loading")
    with pytest.raises(InvalidTransition):
        t.set_state("downloading")


@pytest.mark.parametrize("target", ["idle", "queued", "downloading", "verifying", "loading", "ready"])
def test_fail_from_any_state(target):
    t = ProgressTracker()
    _drive(t, target)
    assert t.snapshot().state == target
    t.fail("x" * 600)
    snap = t.snapshot()
    assert snap.state == "error"
    assert snap.error is not None and len(snap.error) == 500
    assert snap.message == snap.error


def test_percent_unknown_total_is_none():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    t.add_file("r", "a.bin", None, cached=False)
    t.start_file("r", "a.bin")
    t.advance("r", "a.bin", 100)
    snap = t.snapshot()
    assert snap.bytes_total is None
    assert snap.percent is None


def test_percent_known_total_and_clamp():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    t.add_file("r", "a.bin", 100, cached=False)
    t.add_file("r", "b.bin", 300, cached=False)
    t.start_file("r", "a.bin")
    t.advance("r", "a.bin", 200)
    t.start_file("r", "b.bin")
    t.advance("r", "b.bin", 500)
    snap = t.snapshot()
    assert snap.bytes_done <= snap.bytes_total == 400
    assert snap.percent is not None and snap.percent <= 100.0
    assert snap.percent == 100.0


def test_negative_advance_clamps_at_zero():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    t.add_file("r", "a.bin", 100, cached=False)
    t.start_file("r", "a.bin")
    t.advance("r", "a.bin", 50)
    t.advance("r", "a.bin", -80)
    assert t.snapshot().bytes_done == 0


def test_cached_files_excluded_from_bytes():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    t.add_file("r", "config.json", 1200, cached=True)
    t.add_file("r", "model.safetensors", 800, cached=False)
    snap = t.snapshot()
    assert snap.files_done == 1
    assert snap.files_total == 2
    assert snap.bytes_total == 800


def test_concurrent_advance_is_exact():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    for i in range(4):
        t.add_file("r", f"f{i}.bin", 10**6, cached=False)
    stop = threading.Event()
    errors: list[BaseException] = []

    def bump():
        try:
            for i in range(5000):
                t.advance("r", f"f{i % 4}.bin", 1)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    def watch():
        try:
            while not stop.is_set():
                snap = t.snapshot()
                assert snap.bytes_total is not None and snap.bytes_done <= snap.bytes_total
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    watcher = threading.Thread(target=watch)
    watcher.start()
    workers = [threading.Thread(target=bump) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    watcher.join()
    assert not errors
    assert t.snapshot().bytes_done == 40_000


def test_tqdm_adapter_counts_update_only():
    t = ProgressTracker()
    t.begin(MODEL, offline=False)
    cls = tqdm_class_for(t, "r", "f")
    with cls(total=100, initial=10, desc="f", unit="B", unit_scale=True) as bar:
        bar.update(40)
        bar.update_transfer(40)
        bar.set_postfix_str("x")
        bar.some_future_method()
    assert t.snapshot().bytes_done == 50


def test_prefetch_offline_makes_no_hub_calls(monkeypatch):
    class NoCallHub:
        def snapshot_download(self, *a, **kw):
            raise AssertionError("hub must not be called offline")

        hf_hub_download = snapshot_download

    monkeypatch.setattr(mp, "hub_offline", lambda: True)
    t = ProgressTracker()
    prefetch(t, MODEL, [(MODEL, ["*.json"])], hub=NoCallHub())
    snap = t.snapshot()
    assert snap.state == "loading"
    assert snap.offline is True
    assert snap.files == ()


@dataclass
class _Info:
    filename: str
    file_size: int | None
    will_download: bool
    commit_hash: str


class _FakeHub:
    SIZES = {"a.safetensors": 100, "b.safetensors": 200}

    def __init__(self):
        self.snapshots: list[dict] = []
        self.downloads: list[tuple[str, str, str]] = []

    def snapshot_download(self, repo_id, **kw):
        self.snapshots.append(kw)
        if kw.get("dry_run"):
            return [
                _Info("config.json", 1200, False, "abc"),
                _Info("a.safetensors", 100, True, "abc"),
                _Info("b.safetensors", 200, True, "abc"),
            ]
        return []

    def hf_hub_download(self, repo_id, filename, **kw):
        self.downloads.append((repo_id, filename, kw["revision"]))
        size = self.SIZES[filename]
        with kw["tqdm_class"](total=size, initial=0, unit="B") as bar:
            bar.update(size // 2)
            bar.update(size - size // 2)
        return filename


def test_prefetch_downloads_only_missing_files(monkeypatch):
    monkeypatch.setattr(mp, "hub_offline", lambda: False)
    hub = _FakeHub()
    t = ProgressTracker()
    prefetch(t, MODEL, [(MODEL, ["*.json"])], hub=hub)
    snap = t.snapshot()
    assert snap.state == "loading"
    assert snap.percent == 100.0
    assert [d[1] for d in hub.downloads] == ["a.safetensors", "b.safetensors"]
    assert all(d[2] == "abc" for d in hub.downloads)
    real_snapshots = [kw for kw in hub.snapshots if not kw.get("dry_run")]
    assert len(real_snapshots) == 1


def test_prefetch_dry_run_failure_falls_back(monkeypatch):
    monkeypatch.setattr(mp, "hub_offline", lambda: False)

    class BrokenHub:
        def snapshot_download(self, *a, **kw):
            raise RuntimeError("hub API changed")

        hf_hub_download = snapshot_download

    t = ProgressTracker()
    prefetch(t, MODEL, [(MODEL, ["*.json"])], hub=BrokenHub())
    snap = t.snapshot()
    assert snap.state == "loading"
    assert snap.files == ()


def test_prefetch_error_propagates(monkeypatch):
    monkeypatch.setattr(mp, "hub_offline", lambda: False)

    class FlakyHub(_FakeHub):
        def hf_hub_download(self, repo_id, filename, **kw):
            raise OSError("disk full")

    t = ProgressTracker()
    with pytest.raises(OSError):
        prefetch(t, MODEL, [(MODEL, ["*.json"])], hub=FlakyHub())
    t.fail("disk full")  # the caller's pattern
    assert t.snapshot().state == "error"


def test_repos_for_backends():
    base = Settings().embedding
    mlx_repos = mp.repos_for(MODEL, base)
    assert len(mlx_repos) == 2
    assert mlx_repos[0][0] == MODEL
    assert mlx_repos[1] == ("mlx-community/bge-small-en-v1.5-bf16", mp.MLX_EMBED_PATTERNS)
    for backend in ("fastembed", "hash"):
        cfg = EmbeddingCfg(**{**base.model_dump(), "backend": backend})
        assert [r for r, _ in mp.repos_for(MODEL, cfg)] == [MODEL]


def test_import_does_not_load_huggingface_hub():
    code = ("import sys, localrag.models_progress, localrag.api.routes_progress, localrag.model_loader; "
            "print('huggingface_hub' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                         timeout=100)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
