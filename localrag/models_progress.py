"""Model download and load progress: a thread-safe state machine, a tqdm adapter and the prefetch step.

Only stdlib is imported at module level. huggingface_hub, mlx and mlx_lm are imported inside functions,
because this module is imported by app startup and test_offline forbids a huggingface_hub import there.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal, Protocol

log = logging.getLogger(__name__)

State = Literal["idle", "queued", "downloading", "verifying", "loading", "ready", "error"]
STATES: tuple[str, ...] = ("idle", "queued", "downloading", "verifying", "loading", "ready", "error")
FileState = Literal["queued", "downloading", "done", "cached", "error"]

# Allowed transitions. "error" is reachable from every state through fail().
TRANSITIONS: dict[str, frozenset[str]] = {
    "idle":        frozenset({"queued", "loading"}),
    "queued":      frozenset({"downloading", "verifying", "loading"}),
    "downloading": frozenset({"verifying"}),
    "verifying":   frozenset({"downloading", "loading"}),     # next repo may need downloading
    "loading":     frozenset({"ready"}),
    "ready":       frozenset({"idle", "queued", "loading"}),  # model switch
    "error":       frozenset({"idle", "queued", "loading"}),  # retry
}


class InvalidTransition(ValueError):
    pass


MLX_EMBED_PATTERNS: list[str] = ["*.json", "*.safetensors", "*.py", "*.tiktoken", "*.txt", "*.model"]
MLX_LM_FALLBACK_PATTERNS: list[str] = ["*.json", "model*.safetensors", "*.py", "tokenizer.model",
                                       "*.tiktoken", "tiktoken.model", "*.txt", "*.jsonl", "*.jinja"]
MESSAGES: dict[str, str] = {
    "idle": "", "queued": "Checking which model files are needed",
    "downloading": "Downloading model files", "verifying": "Verifying downloaded files",
    "loading": "Loading the model into memory", "ready": "Model ready", "error": "Model download or load failed",
}


@dataclass(frozen=True)
class FileProgress:
    repo_id: str
    filename: str
    bytes_done: int
    bytes_total: int | None        # None when the Hub did not report a size
    state: FileState


@dataclass(frozen=True)
class ProgressSnapshot:
    state: State
    message: str                    # human text, MESSAGES[state] or the error text; rendered with textContent only
    model_id: str | None
    offline: bool                   # True when HF_HUB_OFFLINE was in effect for this run (no network was used)
    current_repo: str | None
    current_file: str | None
    bytes_done: int                 # sum over files that need downloading (cached files excluded)
    bytes_total: int | None         # None if any file to download has an unknown size
    percent: float | None           # see the percent rule below
    files_done: int                 # files in state done or cached
    files_total: int
    files: tuple[FileProgress, ...]
    error: str | None               # at most 500 chars
    started_at: float | None        # epoch seconds
    updated_at: float               # epoch seconds

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = [asdict(f) for f in self.files]
        return d


class ProgressTracker:
    """Thread-safe. One threading.Lock guards all state; snapshot() copies under the lock."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._state: str = "idle"
        self._message_error: str | None = None
        self._model_id: str | None = None
        self._offline = False
        self._current_repo: str | None = None
        self._current_file: str | None = None
        self._started_at: float | None = None
        self._updated_at: float = clock()
        # (repo_id, filename) -> mutable record; insertion order is the listing order
        self._files: dict[tuple[str, str], dict[str, Any]] = {}

    # ---- internal helpers; callers hold self._lock ----
    def _touch(self) -> None:
        self._updated_at = self._clock()

    def _transition(self, target: str) -> None:
        if target == self._state:
            return
        if target not in TRANSITIONS.get(self._state, frozenset()):
            raise InvalidTransition(f"{self._state} -> {target} is not allowed")
        self._state = target
        self._touch()

    def _record(self, repo_id: str, filename: str) -> dict[str, Any] | None:
        return self._files.get((repo_id, filename))

    # ---- public API ----
    def reset(self, model_id: str | None = None) -> None:
        with self._lock:
            self._state = "idle"
            self._message_error = None
            self._model_id = model_id
            self._offline = False
            self._current_repo = None
            self._current_file = None
            self._started_at = None
            self._files.clear()
            self._touch()

    def begin(self, model_id: str, *, offline: bool) -> None:
        with self._lock:
            self._transition("queued")
            self._model_id = model_id
            self._offline = offline
            self._message_error = None
            self._current_repo = None
            self._current_file = None
            self._started_at = self._clock()
            self._files.clear()
            self._touch()

    def add_file(self, repo_id: str, filename: str, size: int | None, *, cached: bool) -> None:
        with self._lock:
            self._files[(repo_id, filename)] = {
                "bytes_done": 0,
                "bytes_total": size,
                "state": "cached" if cached else "queued",
            }
            self._touch()

    def start_file(self, repo_id: str, filename: str, total: int | None = None, initial: int = 0) -> None:
        with self._lock:
            rec = self._record(repo_id, filename)
            if rec is None:
                rec = {"bytes_done": 0, "bytes_total": None, "state": "queued"}
                self._files[(repo_id, filename)] = rec
            if total is not None:
                rec["bytes_total"] = total
            done = max(0, initial)
            if rec["bytes_total"] is not None:
                done = min(done, rec["bytes_total"])
            rec["bytes_done"] = done
            rec["state"] = "downloading"
            self._current_repo = repo_id
            self._current_file = filename
            self._touch()

    def advance(self, repo_id: str, filename: str, n: int) -> None:
        with self._lock:
            rec = self._record(repo_id, filename)
            if rec is None:
                return
            value = rec["bytes_done"] + n
            value = max(0, value)
            if rec["bytes_total"] is not None:
                value = min(value, rec["bytes_total"])
            rec["bytes_done"] = value
            self._touch()

    def finish_file(self, repo_id: str, filename: str) -> None:
        with self._lock:
            rec = self._record(repo_id, filename)
            if rec is None:
                return
            rec["state"] = "done"
            if rec["bytes_total"] is not None:
                rec["bytes_done"] = rec["bytes_total"]
            self._touch()

    def set_state(self, state: State) -> None:
        with self._lock:
            if state not in STATES:
                raise InvalidTransition(f"unknown state {state!r}")
            self._transition(state)

    def fail(self, message: str) -> None:
        with self._lock:
            text = message[:500]
            self._state = "error"
            self._message_error = text
            rec = self._record(self._current_repo or "", self._current_file or "")
            if rec is not None and rec["state"] != "done":
                rec["state"] = "error"
            self._touch()

    def snapshot(self) -> ProgressSnapshot:
        with self._lock:
            files = tuple(
                FileProgress(repo_id=r, filename=f, bytes_done=rec["bytes_done"],
                             bytes_total=rec["bytes_total"], state=rec["state"])
                for (r, f), rec in self._files.items()
            )
            to_download = [f for f in files if f.state != "cached"]
            bytes_done = sum(f.bytes_done for f in to_download)
            if any(f.bytes_total is None for f in to_download):
                bytes_total: int | None = None
            else:
                bytes_total = sum(f.bytes_total or 0 for f in to_download)
            return ProgressSnapshot(
                state=self._state,  # type: ignore[arg-type]
                message=self._message_error if self._state == "error" and self._message_error is not None
                else MESSAGES[self._state],
                model_id=self._model_id,
                offline=self._offline,
                current_repo=self._current_repo,
                current_file=self._current_file,
                bytes_done=bytes_done,
                bytes_total=bytes_total,
                percent=_percent(self._state, bytes_done, bytes_total),
                files_done=sum(1 for f in files if f.state in ("done", "cached")),
                files_total=len(files),
                files=files,
                error=self._message_error,
                started_at=self._started_at,
                updated_at=self._updated_at,
            )


def _percent(state: str, bytes_done: int, bytes_total: int | None) -> float | None:
    if state == "ready":
        return 100.0
    if bytes_total is None or bytes_total == 0:
        return None
    return round(min(100.0, 100 * bytes_done / bytes_total), 1)


_tracker = ProgressTracker()


def get_tracker() -> ProgressTracker:
    return _tracker


def reset_tracker_for_tests() -> ProgressTracker:
    global _tracker
    _tracker = ProgressTracker()
    return _tracker


def tqdm_class_for(tracker: ProgressTracker, repo_id: str, filename: str) -> type:
    """A duck-typed class (deliberately NOT a tqdm subclass: HF would inject disable= and tqdm.update
    returns early when disabled). Only update() counts bytes; the other hooks are no-ops."""

    class _ProgressBar:
        disable = False

        def __init__(self, *args: Any, total: int | None = None, initial: int = 0, **kwargs: Any) -> None:
            self.total = total
            self.n = initial
            tracker.start_file(repo_id, filename, total, initial)

        def update(self, n: int = 1) -> None:
            self.n += n
            tracker.advance(repo_id, filename, n)

        def update_transfer(self, n: int = 1) -> None:  # http_get calls both; counting both would double
            return None

        def update_progress(self, *args: Any, **kwargs: Any) -> None:  # xet path
            return None

        def close(self) -> None:
            return None

        def refresh(self, *args: Any, **kwargs: Any) -> None:
            return None

        def clear(self, *args: Any, **kwargs: Any) -> None:
            return None

        def reset(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_description(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_description_str(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_postfix(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_postfix_str(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_transfer_postfix_str(self, *args: Any, **kwargs: Any) -> None:
            return None

        def __enter__(self) -> _ProgressBar:
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

        def __getattr__(self, name: str) -> Callable[..., None]:
            return lambda *args, **kwargs: None

    return _ProgressBar


class HubApi(Protocol):
    def snapshot_download(self, repo_id: str, **kw: Any) -> Any: ...
    def hf_hub_download(self, repo_id: str, filename: str, **kw: Any) -> Any: ...


class _HuggingFaceHub:
    """Default HubApi: forwards to huggingface_hub, imported only when a method is called."""

    def snapshot_download(self, repo_id: str, **kw: Any) -> Any:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id, **kw)

    def hf_hub_download(self, repo_id: str, filename: str, **kw: Any) -> Any:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id, filename, **kw)


def hub_offline() -> bool:
    """Reads huggingface_hub.constants.HF_HUB_OFFLINE at call time (lazy import). Not os.environ, because
    models.allow_download() flips the constant for an explicit model switch."""
    from huggingface_hub import constants

    return bool(constants.HF_HUB_OFFLINE)


def repos_for(model_id: str, embedding_cfg: Any) -> list[tuple[str, list[str]]]:
    """Chat model first, then the MLX embedder when the embedding backend is mlx. The fastembed and hash
    backends add nothing: fastembed downloads through its own path, so it is reported only as part of the
    indeterminate "loading" state."""
    try:
        from mlx_lm.utils import DEFAULT_ALLOW_PATTERNS

        chat_patterns = list(DEFAULT_ALLOW_PATTERNS)
    except Exception:  # mlx_lm missing or its constant moved: use the known-good list
        chat_patterns = list(MLX_LM_FALLBACK_PATTERNS)
    repos: list[tuple[str, list[str]]] = [(model_id, chat_patterns)]
    if embedding_cfg.backend == "mlx":
        from localrag.rag.embedder import MLX_MODEL_FOR

        embed_repo = MLX_MODEL_FOR.get(embedding_cfg.id)
        if embed_repo is not None:
            repos.append((embed_repo, list(MLX_EMBED_PATTERNS)))
    return repos


def prefetch(tracker: ProgressTracker, model_id: str, repos: list[tuple[str, list[str]]],
             *, hub: HubApi | None = None) -> None:
    """Blocking; run it in a worker thread. hub=None uses huggingface_hub lazily.

    Offline: no hub call of any kind; the tracker goes straight to loading.
    Online: list the files (dry run), download the missing ones one at a time, verify each repo, then
    move to loading. A failed dry-run listing falls back to a silent load; a download or verify error
    propagates to the caller, which calls tracker.fail().
    """
    if hub is None:
        hub = _HuggingFaceHub()
    if hub_offline():
        tracker.begin(model_id, offline=True)
        tracker.set_state("loading")
        return

    tracker.begin(model_id, offline=False)
    listed: list[tuple[str, list[str], list[Any]]] = []
    try:
        for repo, pats in repos:
            infos = list(hub.snapshot_download(repo, allow_patterns=pats, dry_run=True))
            for info in infos:
                tracker.add_file(repo, info.filename, info.file_size, cached=not info.will_download)
            listed.append((repo, pats, infos))
    except Exception:
        log.warning("could not list model files; loading without progress", exc_info=True)
        tracker.reset(model_id)
        tracker.set_state("loading")
        return

    for repo, pats, infos in listed:
        if any(info.will_download for info in infos):
            tracker.set_state("downloading")
            for info in infos:
                if not info.will_download:
                    continue
                hub.hf_hub_download(
                    repo, info.filename, revision=info.commit_hash,
                    tqdm_class=tqdm_class_for(tracker, repo, info.filename),
                )
                tracker.finish_file(repo, info.filename)
        tracker.set_state("verifying")
        hub.snapshot_download(repo, allow_patterns=pats)  # all files cached now: writes refs/main, raises if missing
    tracker.set_state("loading")
