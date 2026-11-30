"""Keep indexing in the background: low thread QoS, a duty-cycle limit, pause/resume, and yielding to chat.

The index job calls Pacer.tick() between units of work (each embedding batch and each file). tick() measures
how long the job worked since the last tick and sleeps long enough to hold the job to `duty` (0.5 = work at
most half the time). Slow batches (a busy GPU) therefore lead to longer sleeps, so the job backs off by
itself when the machine is under load. Thread QoS does not set GPU priority; the duty cycle is the GPU limit.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable

import numpy as np

# macOS QoS classes (sys/qos.h). UTILITY lowers CPU priority. BACKGROUND also confines the thread to efficiency
# cores and throttles its disk I/O; measured, that held the SQLite write lock for up to 9 s and stalled the
# server, so it is not the default.
QOS_CLASSES = {"background": 0x09, "utility": 0x11}
MIN_SLEEP_S = 0.005   # owed sleep below this is carried over, not slept, to avoid tiny syscalls
POLL_S = 0.25         # how often a paused or yielding job re-checks cancel


class JobCancelled(Exception):
    pass


def _libsystem():
    return ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True) if sys.platform == "darwin" else None


def set_thread_qos(name: str) -> bool:
    """Lower the calling thread's QoS class ('background' or 'utility'). No-op off macOS or for 'default'."""
    qos = QOS_CLASSES.get(name)
    lib = _libsystem()
    if qos is None or lib is None:
        return False
    return lib.pthread_set_qos_class_self_np(ctypes.c_uint(qos), ctypes.c_int(0)) == 0


def thread_qos() -> int | None:
    """The calling thread's QoS class, or None off macOS."""
    lib = _libsystem()
    if lib is None:
        return None
    lib.qos_class_self.restype = ctypes.c_uint
    return int(lib.qos_class_self())


class Pacer:
    """Duty-cycle limiter for one index job. Thread-safe for pause()/resume() from the server thread."""

    def __init__(self, duty: float = 0.5, max_sleep_s: float = 2.0, cancel: threading.Event | None = None,
                 yield_to: Callable[[], bool] | None = None):
        self.duty = min(max(duty, 0.05), 1.0)
        self.max_sleep_s = max_sleep_s
        self.cancel = cancel or threading.Event()
        self.yield_to = yield_to
        self.state = "running"          # running | paused | waiting_for_chat
        self._paused = threading.Event()
        self._owed = 0.0
        self.slept_s = 0.0
        self._mark = time.monotonic()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def check(self) -> None:
        if self.cancel.is_set():
            raise JobCancelled()

    def tick(self) -> None:
        """Call between units of work. Sleeps to hold the duty cycle, waits while paused or while chat
        is generating, and raises JobCancelled if the job was cancelled."""
        busy = time.monotonic() - self._mark
        self._owed = min(self._owed + busy * (1.0 - self.duty) / self.duty, self.max_sleep_s)
        if self._owed >= MIN_SLEEP_S:
            self._sleep(self._owed)
            self._owed = 0.0
        self._hold()
        self.check()
        self._mark = time.monotonic()

    def _sleep(self, seconds: float) -> None:
        t = time.monotonic()
        self.cancel.wait(seconds)   # wakes at once on cancel
        self.slept_s += time.monotonic() - t

    def _hold(self) -> None:
        while not self.cancel.is_set():
            if self._paused.is_set():
                self.state = "paused"
            elif self.yield_to is not None and self.yield_to():
                self.state = "waiting_for_chat"
            else:
                break
            self._sleep(POLL_S)
        self.state = "running"


class PacedEmbedder:
    """Wraps an embedder for an index job: embeds a document's chunks in groups of `group` (shortest first)
    and ticks the pacer after each group. Pauses, cancel and the duty cycle then apply inside large
    documents, and chat queries get the embedder between groups. Works with any embedder backend."""

    def __init__(self, inner, pacer: Pacer, group: int):
        self.inner = inner
        self.pacer = pacer
        self.group = max(1, group)
        self.dim = inner.dim

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), self.group):
            idx = order[start:start + self.group]
            out[idx] = self.inner.embed_docs([texts[i] for i in idx])
            self.pacer.tick()
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.inner.embed_query(text)
